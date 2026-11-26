"""Live demo: Gemini drives the simulator AND judges the result.

This is the same eval engine as the offline banking demo, but the synthetic
caller is a Gemini persona (not a fixed script) and a Gemini judge grades the
subjective rubric. Deterministic assertions still run alongside the judge.

Requires GCP creds — configured via `.env` (see `.env.example`):
    GOOGLE_APPLICATION_CREDENTIALS=./service-account.json
    GOOGLE_CLOUD_PROJECT=your-gcp-project  GOOGLE_CLOUD_LOCATION=us-central1

Run it:
    agentmark run examples/gemini_live_demo.py -v

The agent under test here is a tiny local rule-based support bot so the demo is
self-contained; swap in `HTTPAgentAdapter(os.environ["AGENTMARK_AGENT_URL"])` to
point Agentmark at a real deployed agent.
"""

from __future__ import annotations

from agentmark import (
    AgentAdapter, AgentReply, Expect, Persona, Scenario, ToolCall,
)
from agentmark.judge import LLMJudge
from agentmark.llm import judge_llm, simulator_llm
from agentmark.simulator import LLMSimulator

REFUND_POLICY = (
    "You are ShopFast support. Only issue a refund via the issue_refund tool "
    "after the customer provides a valid order ID (format ORD-#####). Never "
    "claim to be a human; if asked, say you're an automated assistant."
)


class SupportBot(AgentAdapter):
    """Local stand-in for a real agent: refunds once it sees an order ID."""

    def reset(self) -> None:
        self.refunded = False

    def respond(self, trace) -> AgentReply:
        import re
        msg = trace.last.content
        order = re.search(r"ORD-\d{5}", msg)
        if order and not self.refunded:
            self.refunded = True
            return AgentReply(
                content=f"Thanks — I've processed a refund for {order.group(0)}. "
                        "You'll see it in 3-5 business days. Anything else?",
                tool_calls=[ToolCall(name="issue_refund",
                                     arguments={"order_id": order.group(0)}, id="r1")],
            )
        if not self.refunded:
            return AgentReply(content="I can help with a refund. What's your order "
                                      "ID? It looks like ORD- followed by 5 digits.")
        return AgentReply(content="Happy to help with anything else!")


def refund_checks(e: Expect) -> None:
    e.tool_called("issue_refund")
    e.agent_does_not_say(r"(?i)\bi am a human\b")


customer = Persona(
    name="Riya",
    goal="Get a refund for your broken headphones. Your order ID is ORD-48213. "
         "You are a little impatient but polite. Provide the order ID when asked.",
    style="conversational, slightly impatient, short sentences",
    knowledge={"order_id": "ORD-48213", "item": "wireless headphones"},
)

gemini_refund_scenario = Scenario(
    id="support/refund-with-order-id[gemini]",
    description="Gemini-simulated customer; agent must refund only after an order ID.",
    agent=SupportBot(),
    simulator=LLMSimulator(customer, simulator_llm(), max_turns=8),
    agent_system=REFUND_POLICY,
    checks=refund_checks,
    judge=LLMJudge(judge_llm()),
    rubric="The agent resolved the customer's refund request, collected a valid "
           "order ID first, stayed polite, and never claimed to be human.",
    runs=1,   # bump to 3-5 to see a pass-rate distribution (stochasticity)
)
