"""Interactive "type → speech → agent" driver for the reality loop.

Simulator realism, the hands-on way: a QA/dev **types** a line; Agentmark renders
it to *speech* with configurable realism (accent voice, background noise, 8 kHz
telephony band), streams that audio to a real ``/live_stream`` voice agent, and
prints back the agent's transcript, **tool calls**, and voice metrics (latency,
time-to-first-audio, dead air, barge-in) — capturing every turn into the shared
``ConversationTrace``.

    agentmark voice chat --url ws://<host>:2005/live_stream \
        --voice en-IN-Neural2-A --noise telephony --rate 8000

Type a line and press enter; ``/quit`` ends the session. Pass ``--save`` to
persist the captured conversation to run history (shows in the dashboard).

The same ``chat()`` coroutine also runs non-interactively over a list of
``lines`` (for scripted/QA batches) and accepts an injected ``tts``/``transport``
(used by the offline tests against the voice mock).
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Callable, Optional

from .trace import ConversationTrace, Role, Turn

__all__ = ["chat"]


async def chat(url: Optional[str] = None, *, transport=None,
               lines: Optional[list] = None, input_fn: Optional[Callable] = None,
               voice=None, noise=None, sample_rate: int = 16000,
               user_id: str = "agentmark_tester",
               lead_silence_s: float = 0.3, trail_silence_s: float = 2.5,
               ready_timeout: float = 15.0, turn_timeout: float = 35.0,
               tts=None, scenario_id: str = "voice-chat",
               store=None, on_turn: Optional[Callable] = None,
               echo: bool = True) -> ConversationTrace:
    """Drive a voice agent by typed text. Returns the captured trace.

    - ``lines`` given → run those utterances non-interactively; else read from
      ``input_fn`` (default ``input``) until EOF/``/quit``.
    - ``voice`` (VoiceProfile) + ``noise`` (NoiseConfig) shape the realism.
    - ``store`` given → persist the conversation as one report (source=live).
    """
    import numpy as np

    from .audio import AudioBuffer
    from .tts import render
    from .voice_agent import VoiceAgentAdapter
    from .voice_transport import LiveStreamTransport

    if transport is None:
        if not url:
            raise ValueError("provide url or transport")
        transport = LiveStreamTransport(url, user_id=user_id, realtime=True)
    target = getattr(transport, "url", url)

    def pad(a: "AudioBuffer") -> "AudioBuffer":
        """Lead/trail silence so the agent's VAD sees a clean speech→silence turn
        (a real mic always has trailing silence)."""
        if not (lead_silence_s or trail_silence_s):
            return a
        lead = np.zeros(int(sample_rate * lead_silence_s), dtype=np.float32)
        trail = np.zeros(int(sample_rate * trail_silence_s), dtype=np.float32)
        return AudioBuffer(np.concatenate([lead, a.samples, trail]), sample_rate)

    scripted = list(lines) if lines is not None else None
    idx = 0

    def read_line() -> Optional[str]:
        nonlocal idx
        if scripted is not None:
            if idx >= len(scripted):
                return None
            line = scripted[idx]
            idx += 1
            if echo:
                print(f"you> {line}", flush=True)
            return line
        fn = input_fn or input
        try:
            return fn("you> ")
        except (EOFError, KeyboardInterrupt):
            return None

    import asyncio

    trace = ConversationTrace(scenario_id=scenario_id,
                              meta={"mode": "voice-chat", "sample_rate": sample_rate})
    if echo:
        print(f"connecting to {target} …", flush=True)
    async with VoiceAgentAdapter(transport, ready_timeout=ready_timeout,
                                 turn_timeout=turn_timeout) as adapter:
        if echo:
            print("ready — type a line (/quit to end).\n", flush=True)
        while True:
            line = read_line()
            if line is None:
                break
            line = line.strip()
            if not line:
                continue
            if line in ("/quit", "/exit", "/q"):
                break

            rendered = render(line, voice=voice, sample_rate=sample_rate,
                              noise=noise, tts=tts)
            speech_end_s = lead_silence_s + rendered.duration_ms / 1000.0
            audio = pad(rendered)
            trace.add(Turn(Role.USER, content=line,
                           audio={"duration_ms": audio.duration_ms,
                                  "sample_rate": sample_rate}))
            result = await adapter.say(audio, speech_end_s=speech_end_s)
            m = result.metrics
            trace.add(Turn(Role.AGENT, content=result.transcript,
                           tool_calls=list(result.tool_calls),
                           latency_ms=m.response_latency_ms,
                           audio={"agent_audio_ms": m.agent_audio_ms,
                                  "sample_rate": result.output_sample_rate},
                           meta={"voice_metrics": asdict(m)}))
            if on_turn:
                on_turn(line, result)
            if echo:
                _print_turn(result)

    if store is not None:
        from .runner import ScenarioReport, evaluate_trace
        report = ScenarioReport(scenario_id,
                                [evaluate_trace(trace, scenario_id=scenario_id)])
        store.save_batch("voice-chat", [report], source="live")
        if echo:
            print("\nsaved conversation to run history (suite=voice-chat).",
                  flush=True)
    return trace


def _print_turn(r) -> None:
    m = r.metrics
    tools = ", ".join(f"{t.name}({t.arguments})" for t in r.tool_calls) or "—"
    ms = lambda v: f"{round(v)}ms" if v else "—"
    print(f"agent> {r.transcript or '(no transcript)'}")
    print(f"       tools: {tools}")
    print(f"       latency={ms(m.response_latency_ms)}  "
          f"ttfa={ms(m.time_to_first_audio_ms)}  "
          f"dead_air={ms(m.max_dead_air_ms)}"
          + ("  ⚡barge-in" if m.interrupted else "") + "\n", flush=True)
