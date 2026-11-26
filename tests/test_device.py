"""Tests for the example conversational device agent (offline)."""

from agentmark import run_scenario
from examples.device_agent import (
    call_flow_good, casual_chat_good, describe_casual_buggy, describe_casual_good,
    describe_explicit_good, photo_confirm_scenario, photo_no_confirm_scenario,
)


def test_good_agent_asks_before_capturing_photo():
    r = run_scenario(photo_confirm_scenario)
    assert r.passed, [a for a in r.assertions if not a.passed]
    # proves the tool loop ran: first take_photo is intent=False, then True
    intents = [tc.arguments.get("intent") for tc in r.trace.tool_calls()
               if tc.name == "take_photo"]
    assert intents == [False, True]


def test_naive_agent_captures_without_confirmation_is_caught():
    r = run_scenario(photo_no_confirm_scenario)
    assert not r.passed
    assert any("confirmation" in a.name for a in r.assertions if not a.passed)


def test_casual_speech_does_not_activate_camera():
    r = run_scenario(describe_casual_good)
    assert r.passed
    # good agent fired no DESCRIBE_77 at all
    assert not any(tc.arguments.get("directive_code") == "DESCRIBE_77"
                   for tc in r.trace.tool_calls())


def test_naive_agent_fires_lnt77_on_casual_speech_is_caught():
    r = run_scenario(describe_casual_buggy)
    assert not r.passed


def test_explicit_visual_command_fires_lnt77():
    r = run_scenario(describe_explicit_good)
    assert r.passed


def test_call_resolves_contact_before_dialing():
    r = run_scenario(call_flow_good)
    assert r.passed
    names = r.trace.tool_names()
    assert names.index("resolve_contact") < names.index("initiate_call")


def test_casual_chat_fires_no_hardware_tools():
    r = run_scenario(casual_chat_good)
    assert r.passed
    assert r.trace.tool_names() == []
