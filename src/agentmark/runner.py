"""The logic loop + scenario definition.

``run_scenario`` drives one conversation: the simulator and the agent alternate
until the caller hangs up or ``max_turns`` is hit, producing a trace. Then the
eval engine runs (deterministic assertions + optional LLM judge). ``evaluate``
runs a scenario ``runs`` times so you can report a pass-rate distribution —
essential because agents are stochastic (a core "hard part" from the build plan).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from .adapter import AgentAdapter
from .assertions import AssertionResult, Expect
from .judge import Judge, JudgeResult
from .simulator import Simulator
from .tools import MockToolServer
from .trace import ConversationTrace, Role, ToolResult, Turn


@dataclass
class Scenario:
    id: str
    agent: AgentAdapter
    simulator: Simulator
    agent_system: str = ""                                  # policy under test
    checks: Optional[Callable[[Expect], None]] = None       # deterministic
    judge: Optional[Judge] = None                           # subjective
    rubric: str = ""
    tools: Optional[MockToolServer] = None                  # Phase 2: execute calls
    max_turns: int = 12
    max_tool_iters: int = 5                                 # tool-loop bound / turn
    runs: int = 1                                           # stochasticity
    description: str = ""


@dataclass
class RunResult:
    scenario_id: str
    trace: ConversationTrace
    assertions: list[AssertionResult] = field(default_factory=list)
    judge: Optional[JudgeResult] = None
    passed: bool = False
    error: Optional[str] = None


@dataclass
class ScenarioReport:
    scenario_id: str
    runs: list[RunResult]
    description: str = ""

    @property
    def pass_rate(self) -> float:
        return sum(r.passed for r in self.runs) / len(self.runs) if self.runs else 0.0

    @property
    def passed(self) -> bool:
        # a scenario passes only if every run passed (report the rate for nuance)
        return all(r.passed for r in self.runs) and bool(self.runs)


def run_scenario(scenario: Scenario) -> RunResult:
    trace = ConversationTrace(scenario_id=scenario.id,
                              meta={"agent_system": scenario.agent_system})
    scenario.simulator.reset()
    scenario.agent.reset()
    if scenario.tools:
        scenario.tools.reset()

    try:
        for _ in range(scenario.max_turns):
            utterance = scenario.simulator.next(trace)
            if not utterance:
                break
            trace.add(Turn(Role.USER, content=utterance))
            _agent_exchange(scenario, trace)
    except Exception as e:  # a crashing agent is a failed run, not a crashed suite
        return RunResult(scenario.id, trace, passed=False, error=repr(e))

    e = Expect(trace)
    if scenario.checks:
        scenario.checks(e)

    judge_result: Optional[JudgeResult] = None
    if scenario.judge and scenario.rubric:
        judge_result = scenario.judge.evaluate(trace, scenario.rubric)

    passed = e.ok and (judge_result.passed if judge_result else True)
    return RunResult(scenario.id, trace, assertions=e.results,
                     judge=judge_result, passed=passed)


def evaluate_trace(trace: ConversationTrace, scenario_id: Optional[str] = None,
                   checks: Optional[Callable[[Expect], None]] = None,
                   judge: Optional[Judge] = None,
                   rubric: str = "") -> RunResult:
    """Run the eval engine over an *already-captured* trace — no live conversation.

    This is the eval half of ``run_scenario`` factored out, so a trace produced
    elsewhere (a recorded production call ingested in Phase 6, a replay, a
    hand-authored fixture) is scored with exactly the same semantics: deterministic
    assertions first, then the optional LLM judge; the run passes only if both do.
    """
    e = Expect(trace)
    if checks:
        checks(e)
    judge_result: Optional[JudgeResult] = None
    if judge and rubric:
        judge_result = judge.evaluate(trace, rubric)
    passed = e.ok and (judge_result.passed if judge_result else True)
    return RunResult(scenario_id or trace.scenario_id, trace,
                     assertions=e.results, judge=judge_result, passed=passed)


def _agent_exchange(scenario: Scenario, trace: ConversationTrace) -> None:
    """One caller turn → the agent's (possibly multi-step) response.

    Without a tool server: the agent replies once; any tool calls are recorded
    but not executed (Phase 1 behavior, preserved).

    With a tool server: run the ReAct-style loop — the agent may call tools, we
    execute them and append a TOOL turn with the results, then re-prompt so the
    agent can read the output and continue. Stops when the agent returns no tool
    calls or ``max_tool_iters`` is hit (a runaway-loop backstop)."""
    for _ in range(scenario.max_tool_iters):
        reply = scenario.agent.respond(trace)
        trace.add(Turn(Role.AGENT, content=reply.content,
                       tool_calls=list(reply.tool_calls)))
        if not reply.tool_calls or scenario.tools is None:
            return
        results: list[ToolResult] = [
            scenario.tools.execute(tc) for tc in reply.tool_calls]
        trace.add(Turn(Role.TOOL, tool_results=results))


def evaluate(scenario: Scenario) -> ScenarioReport:
    runs = [run_scenario(scenario) for _ in range(max(1, scenario.runs))]
    return ScenarioReport(scenario.id, runs, description=scenario.description)
