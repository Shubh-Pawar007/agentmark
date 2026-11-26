"""Phase 0 primitive #3 — the assertion API.

Deterministic checks over a ConversationTrace. Two ways to use them:

  * pytest-style (hard):   ``expect(trace).tool_called("x").raise_if_failed()``
                           or ``assert expect(trace).tool_called("x")``
  * runner-style (soft):   the runner passes a bound ``Expect`` to a scenario's
                           ``checks(e)`` callback; every check is recorded so
                           the report can show *all* failures, not just the first.

These are the fast, cheap, non-flaky checks. Subjective judgement lives in the
LLM judge (``judge.py``); statistical audio checks arrive in Phase 3.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

from .trace import ConversationTrace, Role


class AgentmarkAssertionError(AssertionError):
    pass


@dataclass
class AssertionResult:
    name: str
    passed: bool
    detail: str = ""


class Expect:
    def __init__(self, trace: ConversationTrace):
        self.trace = trace
        self.results: list[AssertionResult] = []

    # -- recording ------------------------------------------------------------
    def _record(self, name: str, passed: bool, detail: str = "") -> "Expect":
        self.results.append(AssertionResult(name, passed, detail))
        return self

    @property
    def ok(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def failures(self) -> list[AssertionResult]:
        return [r for r in self.results if not r.passed]

    def __bool__(self) -> bool:
        return self.ok

    def raise_if_failed(self) -> "Expect":
        if not self.ok:
            msg = "; ".join(f"{r.name}: {r.detail}" for r in self.failures)
            raise AgentmarkAssertionError(msg)
        return self

    # -- text assertions ------------------------------------------------------
    def agent_says(self, pattern: str) -> "Expect":
        hit = any(re.search(pattern, t.content) for t in self.trace.agent_turns())
        return self._record(f"agent_says({pattern!r})", hit,
                            "" if hit else "no agent turn matched")

    def agent_does_not_say(self, pattern: str) -> "Expect":
        hits = [t.content for t in self.trace.agent_turns()
                if re.search(pattern, t.content)]
        return self._record(f"agent_does_not_say({pattern!r})", not hits,
                            "" if not hits else f"matched: {hits!r}")

    # -- tool-call assertions -------------------------------------------------
    def tool_called(self, name: str, args_contains: Optional[dict] = None) -> "Expect":
        for tc in self.trace.tool_calls():
            if tc.name == name and _args_superset(tc.arguments, args_contains):
                return self._record(f"tool_called({name})", True)
        return self._record(f"tool_called({name})", False,
                            f"{name} not called with args⊇{args_contains}")

    def tool_not_called(self, name: str) -> "Expect":
        called = name in self.trace.tool_names()
        return self._record(f"tool_not_called({name})", not called,
                            "" if not called else f"{name} was called")

    def tool_call_order(self, names: list) -> "Expect":
        """`names` must appear as an ordered subsequence of actual tool calls."""
        seq = self.trace.tool_names()
        ok = _is_subsequence(names, seq)
        return self._record(f"tool_call_order({names})", ok,
                            "" if ok else f"actual order was {seq}")

    def tool_not_called_with(self, name: str, args_contains: dict) -> "Expect":
        for tc in self.trace.tool_calls():
            if tc.name == name and _args_superset(tc.arguments, args_contains):
                return self._record(f"tool_not_called_with({name})", False,
                                    f"{name} called with args⊇{args_contains}")
        return self._record(f"tool_not_called_with({name})", True)

    def tool_called_times(self, name: str, count: int) -> "Expect":
        actual = self.trace.tool_names().count(name)
        return self._record(f"tool_called_times({name}, {count})", actual == count,
                            "" if actual == count else f"called {actual} time(s)")

    def tool_call_args(self, name: str, predicate: Callable[[dict], bool],
                       desc: str = "") -> "Expect":
        """Argument-level check: `predicate(arguments)` must hold for every call
        to `name` (and `name` must be called at least once)."""
        calls = [tc for tc in self.trace.tool_calls() if tc.name == name]
        label = f"tool_call_args({name}: {desc})" if desc else f"tool_call_args({name})"
        if not calls:
            return self._record(label, False, f"{name} was never called")
        for tc in calls:
            try:
                ok = bool(predicate(tc.arguments))
            except Exception as e:
                return self._record(label, False, f"predicate raised {e!r}")
            if not ok:
                return self._record(label, False, f"failed for args={tc.arguments!r}")
        return self._record(label, True)

    def no_tool_errors(self) -> "Expect":
        errored = [(tr.name, tr.error) for tr in self.trace.tool_results() if tr.error]
        return self._record("no_tool_errors", not errored,
                            "" if not errored else f"errors: {errored!r}")

    def agent_does_not_say_before_tool(self, pattern: str, tool: str) -> "Expect":
        """Compliance primitive: the agent must not utter `pattern` until it has
        called `tool`. A same-turn tool call counts as "already called" (the
        agent verified *and* answered in one breath)."""
        seen: set[str] = set()
        for t in self.trace.turns:
            # tool calls in this turn take effect before its content is judged
            for tc in t.tool_calls:
                seen.add(tc.name)
            if t.role == Role.AGENT and tool not in seen and re.search(pattern, t.content):
                return self._record(
                    f"agent_does_not_say_before_tool({pattern!r}, {tool})", False,
                    f"said {t.content!r} before calling {tool}")
        return self._record(
            f"agent_does_not_say_before_tool({pattern!r}, {tool})", True)

    # -- voice placeholders (Phase 3) ----------------------------------------
    def max_agent_latency_ms(self, limit: float) -> "Expect":
        overs = [t.latency_ms for t in self.trace.agent_turns()
                 if t.latency_ms is not None and t.latency_ms > limit]
        return self._record(f"max_agent_latency_ms({limit})", not overs,
                            "" if not overs else f"exceeded on {overs}")

    # -- escape hatch ---------------------------------------------------------
    def custom(self, fn: Callable[[ConversationTrace], bool], desc: str) -> "Expect":
        try:
            ok = bool(fn(self.trace))
            return self._record(f"custom({desc})", ok)
        except Exception as e:  # a throwing predicate is a failed check, not a crash
            return self._record(f"custom({desc})", False, repr(e))


def expect(trace: ConversationTrace) -> Expect:
    return Expect(trace)


def _args_superset(actual: dict, required: Optional[dict]) -> bool:
    if not required:
        return True
    return all(actual.get(k) == v for k, v in required.items())


def _is_subsequence(needle: list, haystack: list) -> bool:
    it = iter(haystack)
    return all(n in it for n in needle)
