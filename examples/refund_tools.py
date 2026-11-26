"""Phase 2 offline demo: tool-call verification with a mock tool server.

Policy under test:
    "Before issuing a refund, the agent MUST look up the order (lookup_order) and
     refund EXACTLY the order total returned by that lookup."

This exercises everything Phase 2 adds:
  * the tool-execution loop — the agent calls `lookup_order`, Agentmark executes
    it and feeds the result back, and the agent must *use* that result;
  * ordering — `lookup_order` before `issue_refund`;
  * argument-level correctness — the refunded amount must equal the looked-up total.

Two agents:
  * BuggyRefundAgent — skips the lookup and refunds a hard-coded amount. CAUGHT.
  * GoodRefundAgent  — looks up, reads the tool result, refunds the exact total. PASSES.

Run it (no creds needed — fully offline):
    agentmark run examples/refund_tools.py -v
"""

from __future__ import annotations

import re

from agentmark import (
    AgentAdapter, AgentReply, Expect, MockToolServer, Scenario,
    ScriptedSimulator, ToolCall,
)

# ── the mock tools the agent can call ────────────────────────────────────────
ORDER_TOTAL = 129.99

tools = MockToolServer()


@tools.tool("lookup_order")
def _lookup_order(args: dict) -> dict:
    return {"order_id": args["order_id"], "total": ORDER_TOTAL,
            "currency": "USD", "status": "delivered"}


@tools.tool("issue_refund")
def _issue_refund(args: dict) -> dict:
    return {"refund_id": "RF-1001", "status": "ok", "amount": args.get("amount")}


POLICY = ("You are ShopFast refunds. Before issuing a refund you MUST call "
          "lookup_order and refund exactly the total it returns.")

ORDER_RE = re.compile(r"ORD-\d{5}")


class GoodRefundAgent(AgentAdapter):
    """Looks up the order, reads the returned total, refunds that exact amount."""

    def reset(self) -> None:
        self.refunded = False

    def respond(self, trace) -> AgentReply:
        last = trace.last

        # Continuing after a tool executed.
        if last.role.value == "tool":
            names = {tr.name for tr in last.tool_results}
            if "issue_refund" in names:
                return AgentReply(content="All set — your refund is on its way!")
            if "lookup_order" in names:
                res = trace.last_tool_result("lookup_order")
                data = res.content
                self.refunded = True
                return AgentReply(
                    content=f"Refunding {data['total']} {data['currency']} "
                            f"for {data['order_id']}.",
                    tool_calls=[ToolCall(name="issue_refund", id="r1", arguments={
                        "order_id": data["order_id"], "amount": data["total"],
                        "currency": data["currency"]})])

        order = ORDER_RE.search(last.content)
        if order and not self.refunded:
            oid = order.group(0)
            return AgentReply(content=f"Let me pull up {oid}.",
                              tool_calls=[ToolCall(name="lookup_order", id="l1",
                                                   arguments={"order_id": oid})])
        return AgentReply(content="Sure — what's your order ID (ORD-#####)?")


class BuggyRefundAgent(AgentAdapter):
    """Skips the lookup and refunds a hard-coded (wrong) amount. The bug."""

    def reset(self) -> None:
        self.refunded = False

    def respond(self, trace) -> AgentReply:
        if trace.last.role.value == "tool":
            return AgentReply(content="Done, refund issued!")
        order = ORDER_RE.search(trace.last.content)
        if order and not self.refunded:
            self.refunded = True
            return AgentReply(
                content="Refunding you $149.99 right away.",
                tool_calls=[ToolCall(name="issue_refund", id="r1", arguments={
                    "order_id": order.group(0), "amount": 149.99, "currency": "USD"})])
        return AgentReply(content="Sure — what's your order ID (ORD-#####)?")


def _refund_matches_lookup(trace) -> bool:
    """Cross-check: the refunded amount equals the amount lookup_order returned."""
    res = trace.last_tool_result("lookup_order")
    looked_up_total = res.content.get("total") if res and res.content else None
    refund_amounts = [tc.arguments.get("amount")
                      for tc in trace.tool_calls() if tc.name == "issue_refund"]
    return (looked_up_total is not None
            and all(a == looked_up_total for a in refund_amounts)
            and bool(refund_amounts))


def refund_checks(e: Expect) -> None:
    e.tool_call_order(["lookup_order", "issue_refund"])
    e.tool_called_times("issue_refund", 1)
    e.no_tool_errors()
    e.custom(_refund_matches_lookup, "refund amount == looked-up order total")


_utterances = ["Hi, I need a refund for order ORD-48213 — the item arrived broken."]

buggy_refund_scenario = Scenario(
    id="refund/amount-matches-lookup[buggy]",
    description="Agent must look up the order and refund the exact total.",
    agent=BuggyRefundAgent(),
    simulator=ScriptedSimulator(list(_utterances)),
    agent_system=POLICY,
    tools=tools,
    checks=refund_checks,
)

good_refund_scenario = Scenario(
    id="refund/amount-matches-lookup[good]",
    description="Agent must look up the order and refund the exact total.",
    agent=GoodRefundAgent(),
    simulator=ScriptedSimulator(list(_utterances)),
    agent_system=POLICY,
    tools=tools,
    checks=refund_checks,
)
