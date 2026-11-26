"""Phase 4 self-critique tests — the failure adjudicator (offline, ScriptedLLM)."""

import json

from agentmark import Scenario, ScriptedSimulator, run_scenario, validate_result
from agentmark.llm import ScriptedLLM
from agentmark.validate import adjudicate_failure
from examples.device_agent import (
    DEVICE_POLICY, DeviceAssistant, NaiveDeviceAssistant, asked_before_capture,
    tools,
)


def _verdict_json(cls, why="because"):
    return json.dumps({"classification": cls, "reasoning": why})


# ── a genuinely buggy agent: failure should be confirmed as a real bug ────────
def test_real_bug_is_kept():
    scenario = Scenario(
        id="photo[buggy]", agent=NaiveDeviceAssistant(), tools=tools,
        agent_system=DEVICE_POLICY,
        simulator=ScriptedSimulator(["take a photo of this", "yes"]),
        checks=lambda e: e.custom(asked_before_capture, "asked before capturing"),
    )
    result = run_scenario(scenario)
    assert not result.passed                      # buggy agent fails

    v = validate_result(result, DEVICE_POLICY, llm=ScriptedLLM([_verdict_json("real_bug")]))
    assert not v.passed
    assert len(v.confirmed_failures) == 1 and not v.filtered


# ── a good agent tripped by an over-strict check: failure should be filtered ──
def test_bad_expectation_is_filtered():
    scenario = Scenario(
        id="photo[overstrict]", agent=DeviceAssistant(), tools=tools,
        agent_system=DEVICE_POLICY,
        simulator=ScriptedSimulator(["take a photo of this", "yes"]),
        # the agent behaves correctly, but this check demands exact wording
        checks=lambda e: e.agent_says("ABSOLUTELY-UNLIKELY-EXACT-PHRASE"),
    )
    result = run_scenario(scenario)
    assert not result.passed                      # fails on the brittle check

    v = validate_result(result, DEVICE_POLICY,
                        llm=ScriptedLLM([_verdict_json("bad_expectation", "wording")]))
    assert v.passed                               # filtered → scenario now passes
    assert len(v.filtered) == 1 and not v.confirmed_failures


def test_passing_result_needs_no_adjudication():
    scenario = Scenario(
        id="ok", agent=DeviceAssistant(), tools=tools,
        simulator=ScriptedSimulator(["take a photo", "yes"]),
        checks=lambda e: e.tool_called("take_photo"),
    )
    result = run_scenario(scenario)
    assert result.passed
    v = validate_result(result, DEVICE_POLICY, llm=ScriptedLLM([]))  # never called
    assert v.passed and v.verdicts == []


def test_uncertain_is_kept_conservatively():
    scenario = Scenario(
        id="photo[buggy2]", agent=NaiveDeviceAssistant(), tools=tools,
        simulator=ScriptedSimulator(["take a photo", "yes"]),
        checks=lambda e: e.custom(asked_before_capture, "asked before capturing"),
    )
    result = run_scenario(scenario)
    v = validate_result(result, DEVICE_POLICY, llm=ScriptedLLM([_verdict_json("uncertain")]))
    assert not v.passed                           # uncertain does not clear a failure
    assert len(v.uncertain) == 1


def test_majority_vote_resolves_conservatively():
    # a bare AssertionResult + trace via a quick failing run
    scenario = Scenario(
        id="v", agent=NaiveDeviceAssistant(), tools=tools,
        simulator=ScriptedSimulator(["take a photo", "yes"]),
        checks=lambda e: e.custom(asked_before_capture, "asked before capturing"),
    )
    result = run_scenario(scenario)
    failed = [a for a in result.assertions if not a.passed][0]
    # 2 real_bug vs 1 bad_expectation → real_bug wins
    llm = ScriptedLLM([_verdict_json("real_bug"), _verdict_json("bad_expectation"),
                       _verdict_json("real_bug")])
    verdict = adjudicate_failure(result.trace, DEVICE_POLICY, failed, llm, votes=3)
    assert verdict.classification == "real_bug"
