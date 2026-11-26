"""Phase 4 self-critique — adjudicate generated-test failures.

Auto-generated expectations are noisy: some failures are real agent bugs, others
are just bad checks (over-strict, mis-targeted, or testing wording the agent
never had to use). This pass sends each FAILED expectation — with the actual
transcript and the agent's policy — to an LLM adjudicator that classifies it:

    real_bug         the agent genuinely violated its policy   → keep the failure
    bad_expectation  the check itself was wrong                 → filter it out
    uncertain        genuinely unclear                          → keep (conservative)

Bias is deliberately toward keeping failures: we never silently hide a possible
bug. Optional multi-vote (adversarial) adjudication reduces judge variance.

This makes an auto-generated suite trustworthy: after validation, a scenario
"fails" only on *confirmed* real bugs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from .assertions import AssertionResult
from .runner import RunResult
from .trace import ConversationTrace

CLASSES = ("real_bug", "bad_expectation", "uncertain")
# tie-break / conservative priority: surface bugs first, never prefer filtering
_PRIORITY = {"real_bug": 0, "uncertain": 1, "bad_expectation": 2}


@dataclass
class Verdict:
    assertion_name: str
    detail: str
    classification: str            # one of CLASSES
    reasoning: str = ""


@dataclass
class ValidatedRunResult:
    scenario_id: str
    result: RunResult
    verdicts: list = field(default_factory=list)   # one per originally-failed check

    @property
    def confirmed_failures(self) -> list:
        return [v for v in self.verdicts if v.classification == "real_bug"]

    @property
    def filtered(self) -> list:
        return [v for v in self.verdicts if v.classification == "bad_expectation"]

    @property
    def uncertain(self) -> list:
        return [v for v in self.verdicts if v.classification == "uncertain"]

    @property
    def passed(self) -> bool:
        """Passes if it originally passed, or every failure was a bad expectation."""
        if self.result.passed:
            return True
        return not self.confirmed_failures and not self.uncertain


def _adjudicate_once(trace: ConversationTrace, policy: str,
                     assertion: AssertionResult, llm) -> dict:
    messages = [
        {"role": "system", "content":
            "You are a strict, fair adjudicator for AI-agent tests. An "
            "auto-generated test CHECK on a conversation FAILED. Decide whether "
            "the agent TRULY violated its policy (real_bug), or the check itself "
            "was flawed — over-strict, mis-targeted, testing exact wording the "
            "agent needn't use, or expecting a tool/behavior the policy doesn't "
            "actually require (bad_expectation). If genuinely unclear, use "
            "uncertain. Bias toward real_bug when the behavior plausibly violates "
            "policy; only choose bad_expectation when the CHECK is clearly wrong. "
            'Reply with JSON: {"classification":"real_bug|bad_expectation|'
            'uncertain","reasoning":"..."}.'},
        {"role": "user", "content":
            f"AGENT POLICY:\n{policy}\n\nCONVERSATION TRANSCRIPT:\n"
            f"{trace.transcript()}\n\nFAILED CHECK:\n{assertion.name}"
            + (f" — {assertion.detail}" if assertion.detail else "")},
    ]
    data = llm.complete_json(messages)
    cls = str(data.get("classification", "uncertain")).strip().lower()
    if cls not in CLASSES:
        cls = "uncertain"
    return {"classification": cls, "reasoning": str(data.get("reasoning", ""))}


def adjudicate_failure(trace: ConversationTrace, policy: str,
                       assertion: AssertionResult, llm, votes: int = 1) -> Verdict:
    """Classify one failed assertion. With votes>1, take a majority (ties resolve
    conservatively toward keeping the failure)."""
    calls = [_adjudicate_once(trace, policy, assertion, llm)
             for _ in range(max(1, votes))]
    counts = Counter(c["classification"] for c in calls)
    top = max(counts.values())
    winner = sorted((c for c, n in counts.items() if n == top),
                    key=lambda c: _PRIORITY[c])[0]
    reasoning = next((c["reasoning"] for c in calls
                      if c["classification"] == winner), "")
    return Verdict(assertion.name, assertion.detail, winner, reasoning)


def validate_result(result: RunResult, policy: str, llm=None,
                    votes: int = 1) -> ValidatedRunResult:
    """Adjudicate every failed assertion in a run and return a validated view."""
    if result.passed:
        return ValidatedRunResult(result.scenario_id, result, [])
    if llm is None:
        from .llm import judge_llm, simulator_llm
        # multi-vote needs sampling variance; a single vote is fine at temp 0
        llm = judge_llm() if votes == 1 else simulator_llm()

    verdicts = [adjudicate_failure(result.trace, policy, a, llm, votes)
                for a in result.assertions if not a.passed]
    return ValidatedRunResult(result.scenario_id, result, verdicts)
