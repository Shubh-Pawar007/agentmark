"""Voice Studio /api/send-to-agent — the browser 'Send to agent' path.

Verifies the endpoint renders text → speech and streams it to a /live_stream agent,
returning transcript + tool calls + metrics. Runs offline against the voice mock
with ScriptedTTS (no cloud, no live live).
"""

from __future__ import annotations

import asyncio

from agentmark.audio import AudioBuffer
from agentmark.studio import stream_to_agent
from agentmark.tts import ScriptedTTS, VoiceProfile
from agentmark.voice_mock import MockTurn, MockVoiceAgent
from agentmark.voice_transport import LiveStreamTransport


def _run(coro):
    return asyncio.run(coro)


def test_stream_to_agent_returns_transcript_tools_and_metrics():
    async def body():
        turns = [MockTurn(text="Should I capture it now?",
                          tool={"name": "take_photo", "arguments": {"intent": False}},
                          latency_ms=40, audio_ms=120)]
        async with MockVoiceAgent(turns) as mock:
            audio = ScriptedTTS().synthesize("take a photo of this whiteboard",
                                             VoiceProfile(), 16000)
            return await stream_to_agent(
                audio,
                transport=LiveStreamTransport(mock.url, realtime=False),
                ready_timeout=5, turn_timeout=8)

    d = _run(body())
    assert "capture" in d["transcript"].lower()
    assert d["tool_calls"] == [{"name": "take_photo", "arguments": {"intent": False}}]
    assert d["metrics"]["response_latency_ms"] is not None
    assert d["output_sample_rate"] == 24000       # mock's agent audio rate


def test_send_to_agent_route_wiring(monkeypatch):
    """The FastAPI route: parses SendReq, renders text (ScriptedTTS), calls
    stream_to_agent, returns its JSON. stream_to_agent is stubbed so the route is
    tested without a live agent (and without nested event loops)."""
    from fastapi.testclient import TestClient
    import agentmark.studio as studio

    async def fake(audio, **kw):
        assert audio is not None                      # _render ran and produced audio
        return {"transcript": "Calling now.",
                "tool_calls": [{"name": "initiate_call", "arguments": {"name": "Mohan"}}],
                "metrics": {"response_latency_ms": 120, "time_to_first_audio_ms": 100,
                            "max_dead_air_ms": 0, "agent_audio_ms": 300,
                            "interrupted": False},
                "audio_bytes": 100, "output_sample_rate": 24000}

    monkeypatch.setattr(studio, "stream_to_agent", fake)
    client = TestClient(studio.create_app(tts=ScriptedTTS()))

    resp = client.post("/api/send-to-agent",
                       json={"text": "please call Mohan",
                             "agent_url": "ws://ignored:2005/live_stream"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["tool_calls"][0]["name"] == "initiate_call"
    assert data["transcript"] == "Calling now."

    # empty text is rejected by _render before any agent call
    assert client.post("/api/send-to-agent", json={"text": "  "}).status_code == 400
