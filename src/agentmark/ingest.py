"""Phase 6 — production-call ingestion.

Bring the *same* eval engine to real traffic: take a call that already happened,
normalize it into the SAME ``ConversationTrace`` the sim loops produce, score it
with the same assertions + judge, and persist it (``source="live"``) so it shows
up in the dashboard alongside synthetic runs and becomes raw material for failure
clustering.

Two input shapes are supported, both reusing existing primitives:

  * **Raw ``/live_stream`` messages** — the voice agent's own wire protocol. Each
    server→client message is decoded with the *same* ``LiveStreamTransport``
    parser the reality loop uses (Phase 3), so ingestion never drifts from live
    testing. Agent turns segment on ``turnComplete``; caller turns are supplied
    via ``caller_transcript`` (production logs carry the STT'd user side).

  * **Role-tagged call log** — a portable, provider-agnostic list of turns
    (``{"role": "user"|"agent"|"tool", "text": ..., "tool_calls": [...]}``). Use
    this to ingest calls from any stack by mapping its transcript to this shape.

Dependency-free (stdlib only), like the store — so it runs under PM2 with no
extra installs and never pulls numpy/audio.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Callable, Optional, Union

from .assertions import Expect
from .judge import Judge
from .runner import RunResult, ScenarioReport, evaluate_trace
from .store import RunStore
from .trace import ConversationTrace, Role, ToolCall, ToolResult, Turn
from .voice_transport import AgentEvent, EventKind, LiveStreamTransport

__all__ = [
    "IngestResult", "ingest_call", "to_trace", "call_log_to_trace",
    "live_stream_messages_to_trace",
]

_ROLE = {
    "user": Role.USER, "caller": Role.USER, "human": Role.USER,
    "agent": Role.AGENT, "assistant": Role.AGENT, "bot": Role.AGENT,
    "model": Role.AGENT,
    "tool": Role.TOOL, "function": Role.TOOL,
    "system": Role.SYSTEM,
}


class _LiveStreamDecoder(LiveStreamTransport):
    """Reuse the /live_stream message→event parser without opening a socket.

    ``LiveStreamTransport.to_event`` only reads ``self._out_rate``; skipping
    the network ``__init__`` gives us a pure, offline decoder for recorded logs.
    """

    def __init__(self) -> None:  # noqa: D401 - deliberately no super().__init__
        self._out_rate = None


def _norm_tool_calls(items) -> list[ToolCall]:
    out = []
    for tc in items or []:
        out.append(ToolCall(name=tc["name"], arguments=tc.get("arguments", {}) or {},
                            id=tc.get("id", "")))
    return out


def _norm_tool_results(items) -> list[ToolResult]:
    out = []
    for tr in items or []:
        out.append(ToolResult(name=tr["name"], content=tr.get("content"),
                              error=tr.get("error"), id=tr.get("id", "")))
    return out


# --------------------------------------------------------------------------- #
# Normalizers → ConversationTrace
# --------------------------------------------------------------------------- #
def call_log_to_trace(turns: list, *, scenario_id: str = "live",
                      meta: Optional[dict] = None) -> ConversationTrace:
    """Portable path: a list of role-tagged turns → trace."""
    trace = ConversationTrace(scenario_id=scenario_id,
                              meta={"source": "call_log", **(meta or {})})
    for t in turns:
        role = _ROLE.get(str(t.get("role", "agent")).lower(), Role.AGENT)
        trace.add(Turn(
            role=role,
            content=t.get("text", t.get("content", "")) or "",
            tool_calls=_norm_tool_calls(t.get("tool_calls")),
            tool_results=_norm_tool_results(t.get("tool_results")),
            ts_ms=t.get("ts_ms"),
            latency_ms=t.get("latency_ms"),
            meta=t.get("meta", {}) or {},
        ))
    return trace


def live_stream_messages_to_trace(messages: list, *, scenario_id: str = "live",
                               caller_transcript: Optional[list] = None,
                               meta: Optional[dict] = None) -> ConversationTrace:
    """Decode raw ``/live_stream`` server→client messages into a trace.

    Agent output between ``turnComplete`` markers becomes one AGENT turn (text +
    tool calls + rolled-up audio bytes). Before each agent turn we emit the next
    caller utterance from ``caller_transcript`` (a list of strings, or dicts with
    ``text``/``ts_ms``), since the caller's side is not in the agent's outbound
    stream. Voice metrics (latency/dead-air) are intentionally omitted — a
    recorded log has no reliable wall-clock; that stays the live reality loop's job.
    """
    decoder = _LiveStreamDecoder()
    caller = list(caller_transcript or [])
    trace = ConversationTrace(scenario_id=scenario_id,
                              meta={"source": "live_stream", **(meta or {})})

    # accumulator for the in-progress agent turn
    parts: list[str] = []
    tool_calls: list[ToolCall] = []
    audio_bytes = 0
    out_rate: Optional[int] = None
    interrupted = False
    started = False        # has any agent output arrived for this turn?
    caller_i = 0

    def emit_caller() -> None:
        nonlocal caller_i
        if caller_i < len(caller):
            item = caller[caller_i]
            caller_i += 1
            if isinstance(item, dict):
                trace.add(Turn(Role.USER, content=item.get("text", ""),
                               ts_ms=item.get("ts_ms")))
            else:
                trace.add(Turn(Role.USER, content=str(item)))

    def flush() -> None:
        nonlocal parts, tool_calls, audio_bytes, out_rate, interrupted, started
        if not started:
            return
        audio_meta = None
        if audio_bytes:
            ms = (audio_bytes / 2 / out_rate * 1000.0) if out_rate else None
            audio_meta = {"agent_audio_ms": ms, "audio_bytes": audio_bytes,
                          "sample_rate": out_rate}
        trace.add(Turn(Role.AGENT, content="".join(parts).strip(),
                       tool_calls=list(tool_calls), audio=audio_meta,
                       meta={"interrupted": interrupted} if interrupted else {}))
        parts, tool_calls, audio_bytes, out_rate, interrupted, started = \
            [], [], 0, None, False, False

    for msg in messages:
        ev: AgentEvent = decoder.to_event(msg if isinstance(msg, dict) else {})
        if ev.kind == EventKind.READY:
            continue
        if ev.kind in (EventKind.TRANSCRIPT, EventKind.TOOL_CALL, EventKind.AUDIO):
            if not started:            # first output of a new agent turn
                emit_caller()
                started = True
            if ev.kind == EventKind.TRANSCRIPT and ev.is_final and ev.text:
                parts.append(ev.text)
            elif ev.kind == EventKind.TOOL_CALL and ev.tool:
                tool_calls.append(ev.tool)
            elif ev.kind == EventKind.AUDIO:
                audio_bytes += ev.audio_bytes
                if ev.sample_rate:
                    out_rate = ev.sample_rate
        elif ev.kind == EventKind.INTERRUPT:
            interrupted = True
        elif ev.kind in (EventKind.TURN_COMPLETE, EventKind.CLOSED):
            flush()
    flush()  # trailing turn with no explicit turnComplete

    # any caller utterances after the last agent turn (e.g. a final unanswered ask)
    while caller_i < len(caller):
        emit_caller()
    return trace


def to_trace(source: Union[ConversationTrace, list, dict, str], *,
             scenario_id: str = "live", kind: Optional[str] = None,
             caller_transcript: Optional[list] = None) -> ConversationTrace:
    """Coerce any supported input into a ConversationTrace.

    ``source`` may be a ConversationTrace, a path to a ``.json`` file, a list of
    turns/messages, or a dict wrapper (``{"turns": [...]}`` /
    ``{"messages": [...], "caller_transcript": [...]}``). ``kind`` forces the
    interpretation of a bare list: ``"call_log"`` or ``"live_stream"``.
    """
    if isinstance(source, ConversationTrace):
        return source

    if isinstance(source, str):
        with open(source) as f:
            source = json.load(f)

    if isinstance(source, dict):
        sid = source.get("scenario_id", scenario_id)
        ct = caller_transcript or source.get("caller_transcript")
        if "messages" in source:
            return live_stream_messages_to_trace(
                source["messages"], scenario_id=sid, caller_transcript=ct,
                meta=source.get("meta"))
        turns = source.get("turns", [])
        # A serialized trace also has {"turns": [...]} with role-tagged entries —
        # call_log_to_trace handles both since it reads role/text/tool_calls.
        return call_log_to_trace(turns, scenario_id=sid, meta=source.get("meta"))

    if isinstance(source, list):
        chosen = kind
        if chosen is None:  # sniff: role-tagged turns vs raw wire messages
            first = source[0] if source else {}
            chosen = "call_log" if isinstance(first, dict) and "role" in first \
                else "live_stream"
        if chosen == "call_log":
            return call_log_to_trace(source, scenario_id=scenario_id)
        return live_stream_messages_to_trace(source, scenario_id=scenario_id,
                                          caller_transcript=caller_transcript)

    raise TypeError(f"cannot ingest source of type {type(source).__name__}")


# --------------------------------------------------------------------------- #
# Ingest + evaluate + store
# --------------------------------------------------------------------------- #
@dataclass
class IngestResult:
    trace: ConversationTrace
    result: RunResult
    report: ScenarioReport
    batch_id: Optional[str] = None
    stored: bool = False

    @property
    def passed(self) -> bool:
        return self.result.passed


def ingest_call(source: Union[ConversationTrace, list, dict, str], *,
                scenario_id: str = "live", suite: str = "live",
                kind: Optional[str] = None,
                caller_transcript: Optional[list] = None,
                checks: Optional[Callable[[Expect], None]] = None,
                judge: Optional[Judge] = None, rubric: str = "",
                store: Optional[RunStore] = None,
                persist: bool = True) -> IngestResult:
    """Normalize a live call → trace, evaluate it, and (optionally) persist it.

    The evaluation uses the exact same engine as synthetic runs
    (``evaluate_trace``), so a production failure is judged identically to a sim
    failure. When a ``store`` is given and ``persist`` is true, the result is
    written as a one-report batch tagged ``source="live"`` and appears in the
    dashboard's history immediately.
    """
    trace = to_trace(source, scenario_id=scenario_id, kind=kind,
                     caller_transcript=caller_transcript)
    result = evaluate_trace(trace, scenario_id=scenario_id, checks=checks,
                            judge=judge, rubric=rubric)
    report = ScenarioReport(scenario_id, [result],
                            description="ingested live call")
    batch_id = None
    stored = False
    if persist and store is not None:
        batch_id = store.save_batch(suite, [report], source="live")
        stored = True
    return IngestResult(trace, result, report, batch_id=batch_id, stored=stored)


def ingest_file(path: str, *, store: Optional[RunStore] = None,
                scenario_id: Optional[str] = None, suite: str = "live",
                persist: bool = True) -> IngestResult:
    """Convenience: ingest one ``.json`` call log from disk (no checks/judge —
    just normalize + store, e.g. for bulk backfill). ``scenario_id`` defaults to
    the file stem."""
    sid = scenario_id or os.path.splitext(os.path.basename(path))[0]
    return ingest_call(path, scenario_id=sid, suite=suite, store=store,
                       persist=persist)
