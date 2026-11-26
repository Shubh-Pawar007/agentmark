"""A LIVE voice Scenario with N-run pass-rate against a real /live_stream agent.

Voice agents are stochastic, so a single run tells you little. This defines a
VoiceScenario, runs it N times, and reports a pass-rate distribution through the
same reporting path as the text loop (`print_report`).

Each run gets a FRESH transport (new session) via `transport_factory`.

Prereq: a running agent (see examples/voice_live_agent.py header to start one
locally on :2015).

    python examples/voice_live_scenario.py [ws-url] [runs]
"""

from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentmark import VoiceProfile
from agentmark.report import print_report
from agentmark.voice_transport import LiveStreamTransport
from agentmark.voice_agent import VoiceScenario, evaluate_voice

URL = sys.argv[1] if len(sys.argv) > 1 else "ws://localhost:2015/live_stream"
RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 3


def got_response(trace) -> bool:
    """The agent produced a reply this turn (transcript or audio)."""
    return any(t.content or (t.audio and t.audio.get("agent_audio_ms"))
               for t in trace.agent_turns())


def voice_checks(e) -> None:
    e.custom(got_response, "agent produced a response")
    e.max_agent_latency_ms(5000)          # first output within 5s of user audio end


scenario = VoiceScenario(
    id="device/describe-scene[live]",
    description="Agent responds to 'what do you see' within a latency budget.",
    transport_factory=lambda: LiveStreamTransport(
        URL, user_id="user120323", realtime=True),
    lines=["Hey, what do you see in front of me right now?"],
    voice=VoiceProfile(name="en-IN-Neural2-A"),
    runs=RUNS,
    checks=voice_checks,
)


async def main() -> int:
    print(f"Running '{scenario.id}' × {scenario.runs} against {URL} …\n")
    report = await evaluate_voice(scenario)
    print_report([report], verbose=True, color=True)
    # a little extra: show the transcript + latency each run
    print("\nper-run detail:")
    for i, r in enumerate(report.runs, 1):
        at = r.trace.agent_turns()
        vm = at[0].meta.get("voice_metrics", {}) if at else {}
        txt = at[0].content if at else (r.error or "—")
        print(f"  run {i}: passed={r.passed}  latency="
              f"{vm.get('response_latency_ms') and round(vm['response_latency_ms'])}ms  "
              f"transcript={txt!r}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
