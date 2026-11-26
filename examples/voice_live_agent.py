"""LIVE voice run against a real voice `/live_stream` agent (not the mock).

This drives an actual Gemini-Live-backed agent over the reality loop: render
speech → stream 16 kHz PCM over WebSocket → the agent transcribes, reasons, and
replies with audio → Agentmark captures the transcript, tool calls, and voice
metrics into the shared trace.

Prereqs — a reachable `/live_stream` agent. To run one locally (spare port 2015):

    cd ~/voice_host
    cp credentials/service-account.json credentials/service-account-key.json
    RUN_ENV=local LANGFUSE_TRACING_ENABLED=false LANGFUSE_BASE_URL=http://127.0.0.1:9 \
      .venv/bin/hypercorn src.host.main:app --bind 0.0.0.0:2015 --worker-class uvloop
    #  (Langfuse must be disabled or unreachable-fast, else per-connection setup
    #   blocks 5s and the socket closes before setupComplete.)

Then:  python examples/voice_live_agent.py [ws-url]

Note: voice agents are stochastic — the transcript/response varies per run. Bump
`runs` in a Scenario (or loop here) to see a pass-rate distribution.
"""

from __future__ import annotations

import asyncio
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentmark import AudioBuffer, VoiceProfile, render
from agentmark.voice_transport import LiveStreamTransport
from agentmark.voice_agent import VoiceAgentAdapter

URL = sys.argv[1] if len(sys.argv) > 1 else "ws://localhost:2015/live_stream"


def _utterance(text: str, sr: int = 16000, lead=0.3, trail=2.5) -> AudioBuffer:
    """Render speech with leading/trailing silence so the agent's VAD sees a
    clean speech→silence turn (a real mic stream always has trailing silence)."""
    a = render(text, voice=VoiceProfile(name="en-IN-Neural2-A"), sample_rate=sr)
    pad = lambda s: np.zeros(int(sr * s), dtype=np.float32)
    return AudioBuffer(np.concatenate([pad(lead), a.samples, pad(trail)]), sr)


async def main() -> int:
    audio = _utterance("Hey, what do you see in front of me right now?")
    transport = LiveStreamTransport(URL, user_id="user120323", realtime=True)

    print(f"connecting to {URL} …")
    async with VoiceAgentAdapter(transport, ready_timeout=15, turn_timeout=35) as adapter:
        print(f"ready. streaming {audio.duration_ms:.0f} ms of speech…")
        r = await adapter.say(audio)

    m = r.metrics
    print("\n── live agent response ──")
    print(f"  transcript : {r.transcript!r}")
    print(f"  tool_calls : {[(t.name, t.arguments) for t in r.tool_calls]}")
    print(f"  agent audio: {r.audio_bytes} bytes @ {r.output_sample_rate} Hz "
          f"(~{m.agent_audio_ms and round(m.agent_audio_ms)} ms)")
    print(f"  latency    : {m.response_latency_ms and round(m.response_latency_ms)} ms   "
          f"time-to-first-audio: {m.time_to_first_audio_ms and round(m.time_to_first_audio_ms)} ms")
    got_reply = bool(r.transcript or r.tool_calls or r.audio_bytes)
    print("\n" + ("✅ live reality-loop round-trip succeeded" if got_reply
                  else "⚠️ no agent response (VAD/stochastic — try again)"))
    return 0 if got_reply else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
