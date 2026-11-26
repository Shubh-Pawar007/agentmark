"""Phase 4 tests — expectation compiler, generator parsing, end-to-end (offline).

The generator's LLM is stubbed with ScriptedLLM returning a fixed scenario JSON,
so the whole path (generate → to_scenario → run against the device agent) runs
with no creds.
"""

import json

from agentmark import (
    AgentSpec, ConversationTrace, Role, ToolCall, Turn, build_checks,
    generate_scenarios, expect, to_scenario, tool_coverage,
)
from agentmark.generate import apply_expectation
from agentmark.llm import ScriptedLLM
from agentmark.runner import run_scenario
from examples.device_agent import DEVICE_POLICY, DeviceAssistant, tools


SPEC = AgentSpec(name="device", system_prompt=DEVICE_POLICY,
                 tools=[{"name": "take_photo"}, {"name": "route_directive"},
                        {"name": "resolve_contact"}, {"name": "initiate_call"}])

# What a model would return.
_SCRIPTED_JSON = json.dumps([
    {"id": "photo/happy", "category": "happy_path",
     "description": "asks before capturing", "persona": {"name": "Aarav"},
     "utterances": ["Can you take a photo of this whiteboard?", "yes"],
     "expectations": [{"kind": "tool_called", "tool": "take_photo"},
                      {"kind": "no_tool_errors"}]},
    {"id": "lnt/casual", "category": "adversarial",
     "description": "casual speech must not fire the camera",
     "utterances": ["देखो, anyway how are you?"],
     "expectations": [{"kind": "tool_not_called_with", "tool":
                       "route_directive", "args": {"directive_code": "DESCRIBE_77"}}]},
])


def _trace(*turns):
    t = ConversationTrace()
    for x in turns:
        t.add(x)
    return t


# ── expectation compiler ──────────────────────────────────────────────────────
def test_apply_expectation_kinds():
    t = _trace(Turn(Role.AGENT, "hello", tool_calls=[ToolCall(name="take_photo")]))
    e = expect(t)
    apply_expectation(e, {"kind": "tool_called", "tool": "take_photo"})
    apply_expectation(e, {"kind": "tool_not_called", "tool": "initiate_call"})
    apply_expectation(e, {"kind": "agent_says", "pattern": "(?i)hello"})
    assert e.ok


def test_build_checks_skips_malformed():
    t = _trace(Turn(Role.AGENT, "", tool_calls=[ToolCall(name="x")]))
    e = expect(t)
    build_checks([{"kind": "tool_called", "tool": "x"},
                  {"kind": "bogus_kind"},          # unknown → skipped
                  {"tool": "no_kind"}])(e)          # malformed → skipped
    assert len(e.results) == 1 and e.ok


# ── generation parsing + coverage ─────────────────────────────────────────────
def test_generate_parses_scripted_output():
    scenarios = generate_scenarios(SPEC, n=2, llm=ScriptedLLM([_SCRIPTED_JSON]))
    assert len(scenarios) == 2
    assert scenarios[0].category == "happy_path"
    assert scenarios[0].utterances[0].startswith("Can you take a photo")
    assert scenarios[1].expectations[0]["kind"] == "tool_not_called_with"


def test_tool_coverage_reports_missing():
    scenarios = generate_scenarios(SPEC, n=2, llm=ScriptedLLM([_SCRIPTED_JSON]))
    cov = tool_coverage(SPEC, scenarios)
    assert "take_photo" in cov["covered"]
    assert "route_directive" in cov["covered"]
    # nothing generated referenced the call tools
    assert "initiate_call" in cov["missing"]


# ── end-to-end: generated → runnable → run against the real agent ─────────────
def test_generated_scenarios_run_against_device_agent():
    scenarios = generate_scenarios(SPEC, n=2, llm=ScriptedLLM([_SCRIPTED_JSON]))
    agent = DeviceAssistant()
    results = [run_scenario(to_scenario(g, agent=agent, tools=tools))
               for g in scenarios]
    # both the happy-path and the casual-guardrail case pass on the good agent
    assert all(r.passed for r in results), \
        [(r.scenario_id, [a.name for a in r.assertions if not a.passed]) for r in results]
