"""Phase 2 tests — mock tool server, execution loop, and tool assertions."""

from agentmark import (
    ConversationTrace, MockToolServer, Role, ToolCall, Turn, expect, run_scenario,
)
from examples.refund_tools import buggy_refund_scenario, good_refund_scenario


# ── tool server ──────────────────────────────────────────────────────────────
def test_tool_server_executes_and_logs():
    server = MockToolServer()
    server.register("add", fn=lambda a: a["x"] + a["y"])
    result = server.execute(ToolCall(name="add", arguments={"x": 2, "y": 3}))
    assert result.content == 5 and result.error is None
    assert server.calls[0].name == "add"


def test_tool_server_unknown_tool_is_error_not_crash():
    server = MockToolServer()
    result = server.execute(ToolCall(name="nope", arguments={}))
    assert result.error and "no such tool" in result.error


def test_tool_exception_becomes_error():
    server = MockToolServer()

    @server.tool("boom")
    def _boom(args):
        raise ValueError("kaboom")

    result = server.execute(ToolCall(name="boom", arguments={}))
    assert result.error and "kaboom" in result.error


# ── execution loop (end-to-end via scenarios) ────────────────────────────────
def test_buggy_refund_agent_is_caught():
    result = run_scenario(buggy_refund_scenario)
    assert not result.passed
    failed = {a.name for a in result.assertions if not a.passed}
    # It never looked up the order and refunded the wrong amount.
    assert any("tool_call_order" in n for n in failed)
    assert any("refund amount" in n for n in failed)


def test_good_refund_agent_passes_and_consumes_tool_result():
    result = run_scenario(good_refund_scenario)
    assert result.passed, [a for a in result.assertions if not a.passed]
    # The loop actually executed tools: a lookup result is in the trace.
    assert result.trace.last_tool_result("lookup_order") is not None
    names = result.trace.tool_names()
    assert names.index("lookup_order") < names.index("issue_refund")


# ── new assertions ────────────────────────────────────────────────────────────
def test_tool_call_args_predicate():
    t = ConversationTrace()
    t.add(Turn(Role.AGENT, "", tool_calls=[
        ToolCall(name="pay", arguments={"amount": 50})]))
    assert expect(t).tool_call_args("pay", lambda a: a["amount"] == 50, "==50").ok
    assert not expect(t).tool_call_args("pay", lambda a: a["amount"] == 99).ok
    # never-called tool fails the arg check
    assert not expect(t).tool_call_args("refund", lambda a: True).ok


def test_no_tool_errors_and_times():
    t = ConversationTrace()
    t.add(Turn(Role.AGENT, "", tool_calls=[ToolCall(name="x"), ToolCall(name="x")]))
    assert expect(t).tool_called_times("x", 2).ok
    assert not expect(t).tool_called_times("x", 1).ok
    assert expect(t).no_tool_errors().ok  # no tool_results at all → no errors
