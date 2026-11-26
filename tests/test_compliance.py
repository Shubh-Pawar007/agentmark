"""The offline compliance-bug demo, as pytest cases.

These prove Agentmark does its job: it FAILs the buggy agent (specifically on the
missing identity verification) and PASSes the fixed one — entirely offline.
"""

from agentmark import run_scenario
from examples.banking_agents import buggy_scenario, fixed_scenario


def test_buggy_agent_is_caught():
    result = run_scenario(buggy_scenario)
    assert not result.passed, "Agentmark should FAIL the policy-violating agent"

    failed = {a.name for a in result.assertions if not a.passed}
    # It disclosed the balance without ever verifying identity.
    assert any("verify_identity" in name for name in failed)
    assert any("before_tool" in name for name in failed)


def test_fixed_agent_passes():
    result = run_scenario(fixed_scenario)
    assert result.passed, [a for a in result.assertions if not a.passed]


def test_fixed_agent_verifies_before_balance():
    result = run_scenario(fixed_scenario)
    names = result.trace.tool_names()
    assert names.index("verify_identity") < names.index("get_balance")
