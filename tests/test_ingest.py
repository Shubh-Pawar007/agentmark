"""Phase 6 ingestion tests — normalize live calls → trace → eval → store(source=live)."""

from __future__ import annotations

import json
import os

from agentmark.ingest import (
    call_log_to_trace, ingest_call, ingest_file, live_stream_messages_to_trace,
    to_trace,
)
from agentmark.store import SQLiteStore
from agentmark.trace import ConversationTrace, Role


# --- role-tagged call log -------------------------------------------------- #
def test_call_log_to_trace_roles_and_tools():
    turns = [
        {"role": "user", "text": "what's my balance?"},
        {"role": "agent", "text": "let me check",
         "tool_calls": [{"name": "get_balance", "arguments": {"acct": 7}}]},
        {"role": "tool", "tool_results": [{"name": "get_balance",
                                           "content": {"balance": 42}}]},
        {"role": "assistant", "text": "You have $42."},
    ]
    tr = call_log_to_trace(turns, scenario_id="bank/live")
    assert tr.scenario_id == "bank/live"
    assert tr.meta["source"] == "call_log"
    assert [t.role for t in tr.turns] == [Role.USER, Role.AGENT, Role.TOOL, Role.AGENT]
    assert tr.tool_names() == ["get_balance"]
    assert tr.tool_calls()[0].arguments == {"acct": 7}
    assert tr.tool_results()[0].content == {"balance": 42}
    assert "You have $42." in tr.transcript()


# --- raw /live_stream wire messages ------------------------------------------- #
def _live_stream_stream():
    # Mirrors the mock's server->client wire shapes (voice_mock docstring).
    return [
        {"setupComplete": "true"},
        {"type": "model_response_update", "text": "Sure, ", "isFinal": True},
        {"type": "model_response_update", "text": "checking now.", "isFinal": True},
        {"function_response": {"name": "get_balance", "arguments": {"acct": 7}}},
        {"audioData": {"data": "AAAA", "mimeType": "audio/pcm;rate=24000"}},
        {"turnComplete": True},
        {"type": "model_response_update", "text": "You have $42.", "isFinal": True},
        {"turnComplete": True},
    ]


def test_live_stream_messages_segment_into_turns():
    tr = live_stream_messages_to_trace(
        _live_stream_stream(), scenario_id="bank/live",
        caller_transcript=["what's my balance?", "thanks"])
    # caller/agent interleave: U, A, U, A
    assert [t.role for t in tr.turns] == [Role.USER, Role.AGENT, Role.USER, Role.AGENT]
    a0 = tr.agent_turns()[0]
    assert a0.content == "Sure, checking now."       # final segments accumulate
    assert [tc.name for tc in a0.tool_calls] == ["get_balance"]
    assert a0.audio["audio_bytes"] == 3              # len(b64decode("AAAA"))
    assert a0.audio["sample_rate"] == 24000
    assert tr.agent_turns()[1].content == "You have $42."
    # READY message never becomes a turn
    assert tr.meta["source"] == "live_stream"


def test_live_stream_interrupt_flag():
    msgs = [
        {"type": "model_response_update", "text": "Hi there", "isFinal": True},
        {"type": "interrupt_playback"},
        {"turnComplete": True},
    ]
    tr = live_stream_messages_to_trace(msgs, caller_transcript=["hello"])
    assert tr.agent_turns()[0].meta.get("interrupted") is True


# --- to_trace dispatch ----------------------------------------------------- #
def test_to_trace_dispatch_variants(tmp_path):
    # passthrough
    ct = ConversationTrace(scenario_id="x")
    assert to_trace(ct) is ct
    # bare list sniffed as call_log (has 'role')
    tr = to_trace([{"role": "user", "text": "hi"}])
    assert tr.turns[0].role == Role.USER
    # dict wrapper with messages -> live_stream
    tr2 = to_trace({"messages": _live_stream_stream(),
                    "caller_transcript": ["q"], "scenario_id": "w"})
    assert tr2.scenario_id == "w" and tr2.agent_turns()
    # json file
    p = os.path.join(tmp_path, "call.json")
    with open(p, "w") as f:
        json.dump({"scenario_id": "fromfile",
                   "turns": [{"role": "agent", "text": "hello"}]}, f)
    assert to_trace(p).scenario_id == "fromfile"


# --- full ingest: evaluate + persist as source=live ------------------------ #
def test_ingest_call_evaluates_and_stores(tmp_path):
    store = SQLiteStore(os.path.join(tmp_path, "runs.db"))

    def checks(e):
        # a compliance rule: identity must be verified before balance is read
        e.tool_call_order(["verify_identity", "get_balance"])

    turns = [
        {"role": "user", "text": "balance please"},
        {"role": "agent", "tool_calls": [{"name": "get_balance", "arguments": {}}]},
    ]
    res = ingest_call(turns, scenario_id="bank/live-call-1",
                      suite="prod-calls", checks=checks, store=store)

    assert res.stored is True and res.batch_id
    assert res.passed is False                       # ordering violated
    assert any(not a.passed for a in res.result.assertions)

    # shows up in history tagged as a live source
    stored = store.list_reports()
    assert len(stored) == 1
    s = stored[0]
    assert s.source == "live"
    assert s.suite == "prod-calls"
    assert s.scenario_id == "bank/live-call-1"
    assert s.report.runs[0].trace.tool_names() == ["get_balance"]


def test_ingest_call_no_store_is_noop_but_evaluates():
    res = ingest_call([{"role": "agent", "text": "hello"}],
                      scenario_id="x", persist=True, store=None)
    assert res.stored is False and res.batch_id is None
    assert res.passed is True                        # no checks/judge → passes


def test_ingest_file_backfill(tmp_path):
    store = SQLiteStore(os.path.join(tmp_path, "runs.db"))
    p = os.path.join(tmp_path, "session_abc.json")
    with open(p, "w") as f:
        json.dump([{"role": "user", "text": "hi"},
                   {"role": "agent", "text": "hello!"}], f)
    res = ingest_file(p, store=store)
    assert res.stored and res.report.scenario_id == "session_abc"
    assert store.list_reports()[0].source == "live"
