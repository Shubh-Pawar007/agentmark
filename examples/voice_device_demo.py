"""End-to-end VOICE demo against a local mock agent (no live agent, no creds).

Flow: author text → TTS (offline ScriptedTTS) → 16 kHz PCM → stream over the
`/live_stream` WebSocket to a MockVoiceAgent that mimics the device assistant's
confirm-then-act photo flow → parse the reply into the shared trace → run the
SAME assertions as the text loop, plus voice metrics.

    python examples/voice_device_demo.py
"""

from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentmark import ScriptedTTS, VoiceProfile, expect
from agentmark.voice_mock import MockTurn, MockVoiceAgent
from agentmark.voice_transport import LiveStreamTransport
from agentmark.voice_agent import VoiceAgentAdapter, voice_converse
from examples.device_agent import asked_before_capture

# The mock plays the device agent: ask first (take_photo intent=False), then
# capture after the user confirms (intent=True). Latencies make metrics real.
SCRIPT = [
    MockTurn(text="Do you want me to capture a photo?",
             tool={"name": "take_photo", "arguments": {"intent": False}},
             latency_ms=280, audio_ms=600, audio_chunks=4),
    MockTurn(text="Done — I've captured the photo for you!",
             tool={"name": "take_photo", "arguments": {"intent": True}},
             latency_ms=240, audio_ms=800, audio_chunks=5),
]


async def main() -> int:
    async with MockVoiceAgent(SCRIPT) as agent:
        transport = LiveStreamTransport(agent.url, realtime=False)
        async with VoiceAgentAdapter(transport) as adapter:
            trace = await voice_converse(
                adapter,
                lines=["Can you take a photo of this whiteboard?", "yes please"],
                voice=VoiceProfile(name="en-IN-Neural2-A"),
                tts=ScriptedTTS(),
            )

    print("── transcript ──")
    print(trace.transcript())

    print("\n── voice metrics (per agent turn) ──")
    for i, t in enumerate(trace.agent_turns(), 1):
        vm = t.meta.get("voice_metrics", {})
        print(f"  turn {i}: latency={_ms(vm.get('response_latency_ms'))}  "
              f"ttfa={_ms(vm.get('time_to_first_audio_ms'))}  "
              f"dead_air={_ms(vm.get('max_dead_air_ms'))}  "
              f"agent_audio={_ms(vm.get('agent_audio_ms'))}")

    e = expect(trace)
    e.tool_called("take_photo")
    e.custom(asked_before_capture, "asked for confirmation before capturing")
    e.max_agent_latency_ms(1500)
    e.no_tool_errors()

    print("\n── assertions ──")
    for a in e.results:
        print(f"  {'✓' if a.passed else '✗'} {a.name}"
              + (f"  — {a.detail}" if a.detail else ""))
    ok = e.ok
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


def _ms(v):
    return f"{v:.0f}ms" if isinstance(v, (int, float)) else "—"


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
