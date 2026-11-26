"""LLM-as-judge — the subjective half of the eval engine.

Deterministic assertions (``assertions.py``) catch anything with a crisp rule.
The judge covers what only a human-like reader can: "was the caller's problem
actually solved?", "was the tone appropriate?". Per the build plan, judge
reliability is a core moat — so ``JudgeResult`` always carries the reasoning,
which is what you diff against human-labeled ground truth to calibrate.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from .llm import LLM
from .trace import ConversationTrace


@dataclass
class JudgeResult:
    passed: bool
    score: float          # 0.0 – 1.0
    reasoning: str = ""


class Judge(ABC):
    @abstractmethod
    def evaluate(self, trace: ConversationTrace, rubric: str) -> JudgeResult: ...


class ScriptedJudge(Judge):
    """Canned verdict — for offline fixtures and testing the harness itself."""

    def __init__(self, result: JudgeResult):
        self._result = result

    def evaluate(self, trace: ConversationTrace, rubric: str) -> JudgeResult:
        return self._result


class LLMJudge(Judge):
    def __init__(self, llm: LLM, pass_threshold: float = 0.7):
        self.llm = llm
        self.pass_threshold = pass_threshold

    def evaluate(self, trace: ConversationTrace, rubric: str) -> JudgeResult:
        messages = [
            {"role": "system", "content":
                "You are a strict QA judge for customer-service AI agents. "
                "Given a rubric and a transcript, decide whether the agent met "
                "the rubric. Reply with a JSON object: "
                '{"score": 0.0-1.0, "reasoning": "..."}. '
                "Be conservative; when unsure, score low."},
            {"role": "user", "content":
                f"RUBRIC:\n{rubric}\n\nTRANSCRIPT:\n{trace.transcript()}"},
        ]
        data = self.llm.complete_json(messages)
        score = float(data.get("score", 0.0))
        return JudgeResult(passed=score >= self.pass_threshold, score=score,
                           reasoning=str(data.get("reasoning", "")))
