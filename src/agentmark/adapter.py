"""Phase 0 primitive #2 — the agent adapter interface.

An adapter is the *only* thing that changes when you point Agentmark at a
different agent. It receives the trace so far and returns the agent's next
reply (text + any tool calls it made). Everything else — simulator, eval
engine, reporting — is agent-agnostic.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional

from .trace import ConversationTrace, Role, ToolCall


@dataclass
class AgentReply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class AgentAdapter(ABC):
    """Base class for anything that can play "the agent under test"."""

    def reset(self) -> None:
        """Reset per-conversation state. Called once before each run."""

    @abstractmethod
    def respond(self, trace: ConversationTrace) -> AgentReply:
        """Return the agent's next reply given the conversation so far."""


class CallableAgentAdapter(AgentAdapter):
    """Wrap a plain ``fn(trace) -> AgentReply | str`` as an adapter.

    ``factory`` (optional) rebuilds the callable on ``reset()`` so stateful
    closures start fresh each run.
    """

    def __init__(self, fn: Optional[Callable] = None,
                 factory: Optional[Callable[[], Callable]] = None):
        if fn is None and factory is None:
            raise ValueError("provide fn or factory")
        self._factory = factory
        self._fn = fn or (factory() if factory else None)

    def reset(self) -> None:
        if self._factory:
            self._fn = self._factory()

    def respond(self, trace: ConversationTrace) -> AgentReply:
        out = self._fn(trace)
        return out if isinstance(out, AgentReply) else AgentReply(content=str(out))


class ScriptedAgentAdapter(AgentAdapter):
    """Deterministic canned replies, in order. Useful for offline fixtures."""

    def __init__(self, replies: list):
        self._replies = [
            r if isinstance(r, AgentReply) else AgentReply(content=str(r))
            for r in replies
        ]
        self._i = 0

    def reset(self) -> None:
        self._i = 0

    def respond(self, trace: ConversationTrace) -> AgentReply:
        if self._i >= len(self._replies):
            return AgentReply(content="")
        r = self._replies[self._i]
        self._i += 1
        return r


class HTTPAgentAdapter(AgentAdapter):
    """Talk to a live agent over HTTP (stdlib only, no extra deps).

    Next step (per the build plan): harden this against a real endpoint —
    auth, streaming, and tool-call extraction from the response shape.
    Expects the endpoint to accept ``{"messages": [...]}`` and return
    ``{"content": str, "tool_calls": [{"name","arguments"}]}``.
    """

    def __init__(self, url: str, headers: Optional[dict] = None, timeout: float = 30.0):
        self.url = url
        self.headers = {"content-type": "application/json", **(headers or {})}
        self.timeout = timeout

    def _messages(self, trace: ConversationTrace) -> list[dict]:
        role_map = {Role.USER: "user", Role.AGENT: "assistant",
                    Role.SYSTEM: "system", Role.TOOL: "tool"}
        msgs = []
        if trace.meta.get("agent_system"):
            msgs.append({"role": "system", "content": trace.meta["agent_system"]})
        for t in trace.turns:
            msgs.append({"role": role_map[t.role], "content": t.content})
        return msgs

    def respond(self, trace: ConversationTrace) -> AgentReply:
        import urllib.request

        body = json.dumps({"messages": self._messages(trace)}).encode()
        req = urllib.request.Request(self.url, data=body, headers=self.headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode())
        tool_calls = [
            ToolCall(name=tc["name"], arguments=tc.get("arguments", {}),
                     id=tc.get("id", ""))
            for tc in data.get("tool_calls", [])
        ]
        return AgentReply(content=data.get("content", ""), tool_calls=tool_calls)
