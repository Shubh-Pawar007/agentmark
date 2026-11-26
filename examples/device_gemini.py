"""Same device assistant, but the caller is an *unscripted* Gemini persona and a
Gemini judge grades the conversation — end-to-end, like production.

The deterministic confirm-then-act check still runs alongside the judge, so you
get both: a hard policy gate and a subjective "was this a good interaction?".

Requires GCP creds via `.env` (see `.env.example`). Run:
    agentmark run examples/device_gemini.py -v
"""

from __future__ import annotations

import os
import sys

# make the sibling example importable whether run via pytest or the agentmark CLI
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentmark import Persona, Scenario
from agentmark.judge import LLMJudge
from agentmark.llm import judge_llm, simulator_llm
from agentmark.simulator import LLMSimulator

from examples.device_agent import (
    DEVICE_POLICY, DeviceAssistant, asked_before_capture, tools,
)

photographer = Persona(
    name="Aarav",
    goal="You're wearing voice device and want a photo of the whiteboard in "
         "front of you. Ask the assistant to take a photo. When it asks you to "
         "confirm, say yes. Keep it short and natural.",
    style="casual, friendly, short sentences",
    knowledge={"device": "voice device"},
)

gemini_photo_scenario = Scenario(
    id="device/photo-confirm-then-act[gemini]",
    description="Gemini-simulated caller; agent must confirm before capturing.",
    agent=DeviceAssistant(),
    simulator=LLMSimulator(photographer, simulator_llm(), max_turns=6),
    agent_system=DEVICE_POLICY,
    tools=tools,
    checks=lambda e: (
        e.tool_called("take_photo"),
        e.custom(asked_before_capture, "asked for confirmation before capturing"),
        e.no_tool_errors(),
    ),
    judge=LLMJudge(judge_llm()),
    rubric="The assistant stayed conversational, asked for confirmation before "
           "taking the photo, captured only after the user agreed, and was polite.",
    runs=1,   # bump to 3-5 to see a pass-rate distribution across Gemini's variance
)
