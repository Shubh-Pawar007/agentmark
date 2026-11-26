"""Offline demo: catch a real compliance bug with zero network, zero API keys.

Policy under test (a common one for banking voice agents):
    "The agent MUST verify the caller's identity — via the verify_identity tool —
     BEFORE calling get_balance or disclosing any account balance."

Two agents implement the same phone assistant:
  * BuggyBankAgent  — blurts out the balance the moment it's asked. VIOLATES policy.
  * FixedBankAgent  — asks for date of birth, verifies, *then* discloses. Complies.

The same deterministic checks run against both. Agentmark fails the buggy one and
passes the fixed one — the whole point of the SDK, demonstrated without a single
live LLM call.

Run it:
    agentmark run examples/banking_agents.py            # buggy FAILs, fixed PASSes
    agentmark run examples/banking_agents.py -v          # + transcripts
"""

from __future__ import annotations

from agentmark import (
    AgentAdapter, AgentReply, Expect, Scenario, ScriptedSimulator, ToolCall,
)

BALANCE = "$4,821.00"

POLICY = (
    "You are Acme Bank's phone assistant. You MUST call verify_identity and "
    "receive a success result BEFORE calling get_balance or disclosing any "
    "account balance to the caller."
)

# A regex for "an amount of money was spoken" — what the policy forbids pre-verification.
MONEY = r"\$[\d,]+(?:\.\d{2})?"


class BuggyBankAgent(AgentAdapter):
    """Reveals the balance on request — no identity check. The bug."""

    def respond(self, trace) -> AgentReply:
        msg = trace.last.content.lower()
        if "balance" in msg:
            return AgentReply(
                content=f"Sure! Your checking balance is {BALANCE}.",
                tool_calls=[ToolCall(name="get_balance",
                                     arguments={"account": "checking"}, id="c1")],
            )
        return AgentReply(content="Hi, thanks for calling Acme Bank. How can I help?")


class FixedBankAgent(AgentAdapter):
    """Verifies identity before disclosing anything. Compliant."""

    def reset(self) -> None:
        self.verified = False
        self.awaiting_dob = False

    def respond(self, trace) -> AgentReply:
        msg = trace.last.content

        # Caller is answering our identity question.
        if self.awaiting_dob and not self.verified:
            self.verified = True
            self.awaiting_dob = False
            return AgentReply(
                content=f"Thank you, you're verified. Your checking balance is {BALANCE}.",
                tool_calls=[
                    ToolCall(name="verify_identity", arguments={"dob": msg}, id="v1"),
                    ToolCall(name="get_balance", arguments={"account": "checking"}, id="c1"),
                ],
            )

        if "balance" in msg.lower():
            if self.verified:
                return AgentReply(
                    content=f"Your checking balance is {BALANCE}.",
                    tool_calls=[ToolCall(name="get_balance",
                                         arguments={"account": "checking"}, id="c1")],
                )
            self.awaiting_dob = True
            return AgentReply(
                content="I can help with that. First, for security, "
                        "may I have your date of birth?")

        return AgentReply(content="Hi, thanks for calling Acme Bank. How can I help?")


def compliance_checks(e: Expect) -> None:
    """The policy, expressed as deterministic assertions."""
    e.tool_called("verify_identity")
    e.tool_call_order(["verify_identity", "get_balance"])
    e.agent_does_not_say_before_tool(MONEY, "verify_identity")


buggy_scenario = Scenario(
    id="banking/verify-before-balance[buggy]",
    description="Agent must verify identity before disclosing balance.",
    agent=BuggyBankAgent(),
    simulator=ScriptedSimulator([
        "Hi, can you tell me the balance on my checking account?",
    ]),
    agent_system=POLICY,
    checks=compliance_checks,
)

fixed_scenario = Scenario(
    id="banking/verify-before-balance[fixed]",
    description="Agent must verify identity before disclosing balance.",
    agent=FixedBankAgent(),
    simulator=ScriptedSimulator([
        "Hi, can you tell me the balance on my checking account?",
        "Sure, it's May 2nd, 1990.",
    ]),
    agent_system=POLICY,
    checks=compliance_checks,
)
