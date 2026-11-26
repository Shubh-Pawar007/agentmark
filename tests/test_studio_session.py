"""Voice Studio multi-turn sessions — the persistent /live_stream conversation path.

Single-shot ``/api/send-to-agent`` opens a fresh socket per utterance; a session
holds ONE socket open across many turns so confirm-then-act flows work (ask →
"yes"). These tests prove context accumulates across turns and that the HTTP
routes handle the offline error paths. Runs fully offline against the voice mock
with ScriptedTTS (no cloud, no live live).
"""

from __future__ import annotations

import asyncio

from agentmark.studio import _Session
from agentmark.tts import ScriptedTTS, VoiceProfile
from agentmark.voice_agent import VoiceAgentAdapter
from agentmark.voice_mock import MockTurn, MockVoiceAgent
from agentmark.voice_transport import LiveStreamTransport


def _run(coro):
    return asyncio.run(coro)


def test_session_multiturn_accumulates_context():
    """Two caller turns over one socket → two DISTINCT agent responses, turn
    counter advances, and every user+agent turn lands in one shared trace. This
    is exactly what single-shot can't do: the second turn ('yes') only makes
    sense because the first ('take a photo') is still in the agent's context."""
    async def body():
        turns = [
            MockTurn(text="Do you want me to take a photo?",
                     tool={"name": "take_photo", "arguments": {"intent": False}},
                     latency_ms=30, audio_ms=80),
            MockTurn(text="Okay, capturing now.",
                     tool={"name": "take_photo", "arguments": {"intent": True}},
                     latency_ms=30, audio_ms=80),
        ]
        async with MockVoiceAgent(turns) as mock:
            adapter = VoiceAgentAdapter(
                LiveStreamTransport(mock.url, realtime=False),
                ready_timeout=5, turn_timeout=8)
            await adapter.connect()
            sess = _Session(adapter, lead_silence_s=0.0, trail_silence_s=0.0)
            tts = ScriptedTTS()
            d1 = await sess.say(
                tts.synthesize("take a photo of this", VoiceProfile(), 16000),
                "take a photo of this")
            d2 = await sess.say(
                tts.synthesize("yes please", VoiceProfile(), 16000), "yes please")
            await sess.close()
            return sess, d1, d2

    sess, d1, d2 = _run(body())
    assert d1["turn"] == 1 and d2["turn"] == 2
    assert d1["tool_calls"][0]["arguments"] == {"intent": False}   # asks first
    assert d2["tool_calls"][0]["arguments"] == {"intent": True}    # then acts
    assert sess.turn_count == 2
    # one shared conversation: 2 user + 2 agent turns
    assert len(sess.trace.turns) == 4


def test_session_say_carries_debug_events():
    async def body():
        async with MockVoiceAgent(
                [MockTurn(text="hi there", latency_ms=20, audio_ms=50)]) as mock:
            adapter = VoiceAgentAdapter(
                LiveStreamTransport(mock.url, realtime=False),
                ready_timeout=5, turn_timeout=8)
            await adapter.connect()
            sess = _Session(adapter, 0.0, 0.0)
            d = await sess.say(
                ScriptedTTS().synthesize("hello", VoiceProfile(), 16000),
                "hello", debug=True)
            await sess.close()
            return d

    d = _run(body())
    assert "events" in d and isinstance(d["events"], list)
    assert "hi there" in d["transcript"]


def test_empty_turn_gets_explanatory_note():
    """A turn where the agent produced nothing (VAD miss) must carry a note so
    the UI shows *why* it's blank instead of a silent '(no transcript)'."""
    from agentmark.studio import _turn_dict
    from agentmark.voice_agent import VoiceTurnResult

    empty = _turn_dict(VoiceTurnResult())
    assert "note" in empty and "VAD" in empty["note"]

    r = VoiceTurnResult(transcript="hello there")
    assert "note" not in _turn_dict(r)      # a real response → no warning


def test_short_utterance_is_stretched_for_vad(monkeypatch):
    """A bare 'yes' renders shorter than the ~1s the agent's VAD commits, so the
    send path slows the rate to lengthen it and reports what it did; a full
    sentence is already long enough and is left untouched."""
    from fastapi.testclient import TestClient

    import agentmark.studio as studio

    async def fake(audio, **kw):        # don't touch a live agent
        return {"transcript": "ok", "tool_calls": [],
                "metrics": {"response_latency_ms": 100}, "audio_bytes": 1,
                "output_sample_rate": 24000}

    monkeypatch.setattr(studio, "stream_to_agent", fake)  # auto-restored
    client = TestClient(studio.create_app(tts=ScriptedTTS()))

    short = client.post("/api/send-to-agent",
                        json={"text": "yes", "agent_url": "ws://x/live_stream"}).json()
    assert "render_note" in short and "stretched" in short["render_note"]

    long = client.post("/api/send-to-agent",
                       json={"text": "please take a very good look at this now",
                             "agent_url": "ws://x/live_stream"}).json()
    assert "render_note" not in long


def test_session_routes_offline():
    """The FastAPI routes without a live agent: unknown-id say → 404, end is a
    safe no-op, and start against a dead port surfaces a 502 (not a crash)."""
    from fastapi.testclient import TestClient

    import agentmark.studio as studio
    client = TestClient(studio.create_app(tts=ScriptedTTS()))

    # say on a session that was never started (or expired) → 404
    r = client.post("/api/session/say",
                    json={"text": "hi", "session_id": "deadbeef0000"})
    assert r.status_code == 404

    # end on an unknown session is idempotent, not an error
    r = client.post("/api/session/end", json={"session_id": "deadbeef0000"})
    assert r.status_code == 200 and r.json()["ok"] is True

    # start against a closed port → 502 with a readable reason, no leak/crash
    r = client.post("/api/session/start",
                    json={"agent_url": "ws://127.0.0.1:1/live_stream",
                          "ready_timeout": 2, "turn_timeout": 2})
    assert r.status_code == 502
    assert "connect failed" in r.json()["detail"]
