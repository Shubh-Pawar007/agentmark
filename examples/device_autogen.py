"""Phase 4 demo: auto-generate a scenario suite for the device agent, then run it.

One Gemini call designs a diverse suite (happy / edge / adversarial) from the
agent's system prompt + tools; the generated scenarios then run offline against
the real DeviceAssistant. Adversarial cases often surface phrasings the agent
mishandles — which is exactly the point.

    python examples/device_autogen.py        # needs .env (Gemini)
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentmark import AgentSpec, generate_scenarios, to_scenario, tool_coverage
from agentmark.runner import run_scenario
from examples.device_agent import DEVICE_POLICY, DeviceAssistant, tools

# The agent's contract, as the generator sees it (mirrors voice_host tools).
agent_spec = AgentSpec(
    name="voice-device",
    system_prompt=DEVICE_POLICY,
    tools=[
        {"name": "take_photo", "description":
            "Capture a photo with the device camera. CONFIRM-THEN-ACT: ask first "
            "(intent=false), capture only after the user says yes (intent=true).",
         "parameters": {"user_query": "str", "intent": "bool"}},
        {"name": "start_live_ai", "description":
            "Start the live camera feed. CONFIRM-THEN-ACT.",
         "parameters": {"user_query": "str", "did_user_said_start_live_ai": "bool"}},
        {"name": "route_directive", "description":
            "Describe-scene. directive_code=DESCRIBE_77 ONLY on an explicit visual "
            "command; NULL_DIRECTIVE for casual/ambiguous speech in any language.",
         "parameters": {"directive_code": "DESCRIBE_77|NULL_DIRECTIVE",
                        "user_query": "str", "is_user_confirming": "bool"}},
        {"name": "resolve_contact", "description":
            "Look up a contact. Must be called BEFORE initiate_call.",
         "parameters": {"contact_name": "str", "did_user_said_call": "bool"}},
        {"name": "initiate_call", "description": "Place the call after resolving.",
         "parameters": {"name": "str", "phone_number": "str"}},
    ],
)


def main() -> int:
    generated = generate_scenarios(agent_spec, n=8)
    print(f"Generated {len(generated)} scenarios.\n")

    agent = DeviceAssistant()
    passed = 0
    for g in generated:
        scenario = to_scenario(g, agent=agent, tools=tools)
        result = run_scenario(scenario)
        passed += result.passed
        mark = "PASS" if result.passed else "FAIL"
        print(f"  [{mark}] ({g.category}) {g.id}")
        if not result.passed:
            for a in result.assertions:
                if not a.passed:
                    print(f"         ✗ {a.name}"
                          + (f" — {a.detail}" if a.detail else ""))

    cov = tool_coverage(agent_spec, generated)
    print(f"\n{passed}/{len(generated)} generated scenarios passed against the agent")
    print(f"tool coverage: {cov['covered']}"
          + (f"  MISSING: {cov['missing']}" if cov["missing"] else "  (all tools covered)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
