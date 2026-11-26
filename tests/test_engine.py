"""Unit tests for the Phase 0 primitives and the LLM-backed pieces (offline)."""

from agentmark import (
    ConversationTrace, Persona, Role, ScriptedLLM, ToolCall, Turn, expect,
)
from agentmark.simulator import LLMSimulator


def _trace_with(*turns):
    t = ConversationTrace(scenario_id="t")
    for turn in turns:
        t.add(turn)
    return t


def test_assertions_tool_order_and_subsequence():
    t = _trace_with(
        Turn(Role.AGENT, "ok", tool_calls=[ToolCall(name="a")]),
        Turn(Role.AGENT, "ok", tool_calls=[ToolCall(name="b")]),
    )
    assert expect(t).tool_call_order(["a", "b"]).ok
    assert not expect(t).tool_call_order(["b", "a"]).ok


def test_says_before_tool_same_turn_allowed():
    # verifying and answering in one turn is compliant
    t = _trace_with(
        Turn(Role.AGENT, "Your balance is $100.00",
             tool_calls=[ToolCall(name="verify_identity")]),
    )
    assert expect(t).agent_does_not_say_before_tool(r"\$\d+", "verify_identity").ok


def test_says_before_tool_violation_caught():
    t = _trace_with(Turn(Role.AGENT, "Your balance is $100.00"))
    assert not expect(t).agent_does_not_say_before_tool(r"\$\d+", "verify_identity").ok


def test_tool_called_with_args_superset():
    t = _trace_with(Turn(Role.AGENT, "", tool_calls=[
        ToolCall(name="get_balance", arguments={"account": "checking", "fmt": "usd"})]))
    assert expect(t).tool_called("get_balance", args_contains={"account": "checking"}).ok
    assert not expect(t).tool_called("get_balance", args_contains={"account": "savings"}).ok


def test_trace_roundtrips_to_json():
    t = _trace_with(Turn(Role.USER, "hi"), Turn(Role.AGENT, "hello"))
    assert "hello" in t.to_json()


def test_llm_simulator_ends_on_end_token():
    sim = LLMSimulator(Persona(name="Pat"), ScriptedLLM(["Hello?", "[END]"]))
    trace = ConversationTrace()
    assert sim.next(trace) == "Hello?"
    trace.add(Turn(Role.AGENT, "How can I help?"))
    assert sim.next(trace) is None


def test_scripted_llm_exhaustion_raises():
    llm = ScriptedLLM(["only one"])
    assert llm.complete([]) == "only one"
    try:
        llm.complete([])
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError on exhaustion")
