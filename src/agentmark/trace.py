"""Phase 0 primitive #1 — the conversation trace schema.

Both the logic loop (text) and the reality loop (voice) emit *this same* trace.
It is the single artifact the eval engine consumes, so it is deliberately
modality-agnostic: text fields are always present; voice-only fields
(``latency_ms``, ``audio``) are optional and simply ``None`` in the text loop.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Iterable, Optional


class Role(str, Enum):
    SYSTEM = "system"   # policy / instructions given to the agent under test
    USER = "user"       # the simulated caller (driven by the simulator)
    AGENT = "agent"     # the agent under test
    TOOL = "tool"       # a tool/function result


@dataclass
class ToolCall:
    """A single tool/function invocation the agent chose to make."""
    name: str
    arguments: dict = field(default_factory=dict)
    id: str = ""


@dataclass
class ToolResult:
    """The result returned for a prior ToolCall (populated in Phase 2)."""
    name: str
    content: Any = None
    error: Optional[str] = None
    id: str = ""


@dataclass
class Turn:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    ts_ms: Optional[float] = None        # wall-clock offset from call start
    latency_ms: Optional[float] = None   # reality loop: response latency
    audio: Optional[dict] = None         # reality loop: {duration_ms, snr_db, ...}
    meta: dict = field(default_factory=dict)


@dataclass
class ConversationTrace:
    scenario_id: str = ""
    turns: list[Turn] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    # -- construction helpers -------------------------------------------------
    def add(self, turn: Turn) -> Turn:
        self.turns.append(turn)
        return turn

    def user(self, content: str, **kw: Any) -> Turn:
        return self.add(Turn(Role.USER, content=content, **kw))

    def agent(self, content: str = "", tool_calls: Optional[list[ToolCall]] = None,
              **kw: Any) -> Turn:
        return self.add(Turn(Role.AGENT, content=content,
                             tool_calls=list(tool_calls or []), **kw))

    # -- read helpers ---------------------------------------------------------
    @property
    def last(self) -> Optional[Turn]:
        return self.turns[-1] if self.turns else None

    def by_role(self, role: Role) -> list[Turn]:
        return [t for t in self.turns if t.role == role]

    def agent_turns(self) -> list[Turn]:
        return self.by_role(Role.AGENT)

    def user_turns(self) -> list[Turn]:
        return self.by_role(Role.USER)

    def tool_call_events(self) -> list[tuple[int, ToolCall]]:
        """Flattened, ordered ``(turn_index, ToolCall)`` across the whole trace."""
        out: list[tuple[int, ToolCall]] = []
        for i, t in enumerate(self.turns):
            for tc in t.tool_calls:
                out.append((i, tc))
        return out

    def tool_calls(self) -> list[ToolCall]:
        return [tc for _, tc in self.tool_call_events()]

    def tool_names(self) -> list[str]:
        return [tc.name for tc in self.tool_calls()]

    def tool_result_events(self) -> list[tuple[int, ToolResult]]:
        """Flattened, ordered ``(turn_index, ToolResult)`` across the trace."""
        out: list[tuple[int, ToolResult]] = []
        for i, t in enumerate(self.turns):
            for tr in t.tool_results:
                out.append((i, tr))
        return out

    def tool_results(self) -> list[ToolResult]:
        return [tr for _, tr in self.tool_result_events()]

    def last_tool_result(self, name: str) -> Optional[ToolResult]:
        """Most recent result for `name` (what an agent reads to continue)."""
        for _, tr in reversed(self.tool_result_events()):
            if tr.name == name:
                return tr
        return None

    # -- serialization --------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        for t in d["turns"]:
            t["role"] = t["role"].value if isinstance(t["role"], Role) else t["role"]
        return d

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.to_dict(), default=str, **kw)

    def transcript(self) -> str:
        lines = []
        for t in self.turns:
            role = t.role.value if isinstance(t.role, Role) else t.role
            if t.content:
                lines.append(f"{role:>5}: {t.content}")
            for tc in t.tool_calls:
                lines.append(f"     ↳ tool_call {tc.name}({_fmt_args(tc.arguments)})")
            for tr in t.tool_results:
                status = f"error={tr.error!r}" if tr.error else repr(tr.content)
                lines.append(f"     ↲ tool_result {tr.name} → {status}")
        return "\n".join(lines)


def _fmt_args(args: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())
