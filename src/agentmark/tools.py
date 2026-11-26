"""Phase 2 — the mock tool server.

Register the tools your agent can call, and Agentmark executes them during the
run: it turns each ``ToolCall`` the agent emits into a ``ToolResult`` that gets
fed back into the conversation (see the tool-execution loop in ``runner.py``).
That closes the loop — the agent actually *receives* tool output and continues —
so you can assert on real behavior: right tool, right arguments, right order,
and correct use of the returned data.

A tool is either a callable ``fn(arguments: dict) -> Any`` or a fixed
``returns=`` value. Exceptions raised by a tool become ``ToolResult.error``
rather than crashing the run, so you can also test how an agent handles tool
failures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .trace import ToolCall, ToolResult


@dataclass
class Tool:
    name: str
    fn: Optional[Callable[[dict], Any]] = None
    returns: Any = None            # fixed return value if fn is None

    def invoke(self, arguments: dict) -> Any:
        if self.fn is not None:
            return self.fn(arguments)
        return self.returns


@dataclass
class ToolInvocation:
    name: str
    arguments: dict
    result: ToolResult


class MockToolServer:
    """A registry + executor for the agent's tools, with a call log for spying."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self.calls: list[ToolInvocation] = []

    # -- registration ---------------------------------------------------------
    def register(self, name: str, fn: Optional[Callable[[dict], Any]] = None,
                 returns: Any = None) -> "MockToolServer":
        self._tools[name] = Tool(name=name, fn=fn, returns=returns)
        return self

    def tool(self, name: str) -> Callable:
        """Decorator form: ``@server.tool("lookup_order")``."""
        def deco(fn: Callable[[dict], Any]) -> Callable[[dict], Any]:
            self.register(name, fn=fn)
            return fn
        return deco

    # -- execution ------------------------------------------------------------
    def execute(self, call: ToolCall) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            result = ToolResult(name=call.name, error=f"no such tool: {call.name}",
                                id=call.id)
        else:
            try:
                result = ToolResult(name=call.name, content=tool.invoke(call.arguments),
                                    id=call.id)
            except Exception as e:  # tool failures are data, not crashes
                result = ToolResult(name=call.name, error=repr(e), id=call.id)
        self.calls.append(ToolInvocation(call.name, dict(call.arguments), result))
        return result

    def reset(self) -> None:
        self.calls.clear()

    @property
    def registered(self) -> list:
        return list(self._tools)
