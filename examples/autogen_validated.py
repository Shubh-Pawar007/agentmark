"""Phase 4 end-to-end: generate → run → self-critique.

Generates a scenario suite for the device agent, runs it, then adjudicates every
failure so the final verdict separates REAL bugs from bad (over-strict / mis-
targeted) generated checks. This is what makes an auto-generated suite trustworthy.

    python examples/autogen_validated.py       # needs .env (Gemini)
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentmark import generate_scenarios, to_scenario, validate_result
from agentmark.runner import run_scenario
from examples.device_autogen import agent_spec
from examples.device_agent import DeviceAssistant, tools


def main() -> int:
    generated = generate_scenarios(agent_spec, n=8)
    print(f"Generated {len(generated)} scenarios.\n")

    agent = DeviceAssistant()
    raw_pass = validated_pass = 0
    total_filtered = total_confirmed = 0

    for g in generated:
        result = run_scenario(to_scenario(g, agent=agent, tools=tools))
        raw_pass += result.passed

        v = validate_result(result, agent_spec.system_prompt)  # Gemini adjudicates
        validated_pass += v.passed

        status = "PASS" if v.passed else "REAL BUG"
        if result.passed:
            status = "PASS"
        print(f"  [{status}] ({g.category}) {g.id}")
        for verdict in v.filtered:
            total_filtered += 1
            print(f"         ~ filtered false-failure: {verdict.assertion_name}")
            print(f"           ↳ {verdict.reasoning[:110]}")
        for verdict in v.confirmed_failures:
            total_confirmed += 1
            print(f"         ✗ CONFIRMED bug: {verdict.assertion_name}")
            print(f"           ↳ {verdict.reasoning[:110]}")

    print(f"\nraw:        {raw_pass}/{len(generated)} passed")
    print(f"validated:  {validated_pass}/{len(generated)} passed "
          f"({total_filtered} false-failures filtered, "
          f"{total_confirmed} real bugs confirmed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
