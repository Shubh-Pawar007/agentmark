"""The persona-driven simulator — Agentmark's synthetic caller.

It plays the human on the other end of the line. ``next(trace)`` returns the
caller's next utterance, or ``None`` to hang up. Offline runs use
``ScriptedSimulator`` (deterministic); live runs use ``LLMSimulator`` with a
persona so conversations vary and stress the agent realistically.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from .llm import LLM
from .trace import ConversationTrace, Role


@dataclass
class Persona:
    name: str
    goal: str = ""
    style: str = ""                     # e.g. "terse, impatient, mild accent"
    traits: list[str] = field(default_factory=list)
    knowledge: dict = field(default_factory=dict)  # facts the caller "knows"

    def system_prompt(self) -> str:
        parts = [f"You are role-playing a caller named {self.name} talking to a "
                 "customer-service AI agent on the phone. Stay in character. "
                 "Speak only as the caller, one short turn at a time."]
        if self.goal:
            parts.append(f"Your goal: {self.goal}")
        if self.style:
            parts.append(f"Your speaking style: {self.style}.")
        if self.traits:
            parts.append("Traits: " + ", ".join(self.traits) + ".")
        if self.knowledge:
            facts = "; ".join(f"{k}={v}" for k, v in self.knowledge.items())
            parts.append(f"Facts you know about yourself: {facts}.")
        parts.append("When your goal is met or the call should end, reply with "
                     "exactly [END].")
        return "\n".join(parts)


class Simulator(ABC):
    def reset(self) -> None:
        ...

    @abstractmethod
    def next(self, trace: ConversationTrace) -> Optional[str]:
        """Next caller utterance, or None to end the call."""


class ScriptedSimulator(Simulator):
    def __init__(self, utterances: list[str]):
        self._utterances = list(utterances)
        self._i = 0

    def reset(self) -> None:
        self._i = 0

    def next(self, trace: ConversationTrace) -> Optional[str]:
        if self._i >= len(self._utterances):
            return None
        u = self._utterances[self._i]
        self._i += 1
        return u


class LLMSimulator(Simulator):
    END = "[END]"

    def __init__(self, persona: Persona, llm: LLM, max_turns: int = 12):
        self.persona = persona
        self.llm = llm
        self.max_turns = max_turns
        self._turns_taken = 0

    def reset(self) -> None:
        self._turns_taken = 0

    def _messages(self, trace: ConversationTrace) -> list[dict]:
        # From the caller's POV: the caller's own past lines are "assistant",
        # the agent-under-test's lines are "user".
        msgs = [{"role": "system", "content": self.persona.system_prompt()}]
        for t in trace.turns:
            if t.role == Role.USER:
                msgs.append({"role": "assistant", "content": t.content})
            elif t.role == Role.AGENT:
                msgs.append({"role": "user", "content": t.content})
        if not trace.turns:
            msgs.append({"role": "user",
                         "content": "(the agent has answered the phone)"})
        return msgs

    def next(self, trace: ConversationTrace) -> Optional[str]:
        if self._turns_taken >= self.max_turns:
            return None
        self._turns_taken += 1
        reply = self.llm.complete(self._messages(trace)).strip()
        if not reply or self.END in reply:
            return None
        return reply
