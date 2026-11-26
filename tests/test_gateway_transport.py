"""Validate the GATEWAY path (GatewayTransport) end-to-end, offline.

The real device client talks to ``gateway_server``, not the host
directly. That path differs from the direct ``/live_stream`` transport in three ways
this suite locks in against the ``MockGatewayServer``:

  1. the wire is wrapped in a ``{"result":{…}}`` envelope and the ready gate is
     ``{"result":{"setupComplete":true}}`` (no CLIENT_AUDIO_READY);
  2. the gateway forwards only AUDIO to the client — **no transcript** — so the
     transcript is recovered by STT (here a deterministic ``ScriptedSTT``);
  3. tool calls surface as ``result.toolResponse``.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os

from agentmark.stt import ScriptedSTT
from agentmark.tts import ScriptedTTS, VoiceProfile
from agentmark.voice_agent import VoiceScenario, evaluate_voice
from agentmark.voice_mock import MockGatewayServer, MockTurn
from agentmark.voice_transport import GatewayTransport

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scenarios", "live_voice.py")


def _run(coro):
    return asyncio.run(coro)


def _load():
    spec = importlib.util.spec_from_file_location("live_voice", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gateway_factory(url):
    # token is required by the transport (the real gateway authenticates it); the
    # mock ignores the query string. realtime=False delivers audio instantly.
    return lambda: GatewayTransport(url, token="dummy-jwt", realtime=False)


def test_provides_transcript_is_false():
    """The gateway transport advertises that it does NOT carry the transcript, which
    is what tells the engine to STT the audio."""
    t = GatewayTransport("ws://x/", token="dummy")
    assert t.provides_transcript is False


def test_requires_token():
    import pytest
    with pytest.raises(ValueError):
        GatewayTransport("ws://x/", token="")


def test_gateway_recovers_transcript_via_stt_and_surfaces_tool():
    """Audio-only turn 1 + tool turn 2 over the gateway envelope. STT fills the
    transcript the gateway dropped; the tool call surfaces from ``toolResponse``;
    voice metrics are measured."""
    async def body():
        turns = [
            MockTurn(text="(ask)", latency_ms=20, audio_ms=120, audio_chunks=2),
            MockTurn(text="(capture)",
                     tool={"name": "take_photo", "session_ends": True},
                     latency_ms=20, audio_ms=120, audio_chunks=2),
        ]
        async with MockGatewayServer(turns) as mock:
            sc = VoiceScenario(
                id="gateway/photo",
                transport_factory=_gateway_factory(mock.url),
                lines=["take a photo of this", "yes please"],
                tts=ScriptedTTS(), voice=VoiceProfile(name="en-IN-Neural2-A"),
                sample_rate=16000, runs=1, lead_silence_s=0.0, trail_silence_s=0.0,
                stt=ScriptedSTT(["Do you want me to capture a photo?",
                                 "Okay, I've taken the photo."]),
                checks=lambda e: (e.tool_called("take_photo"), e.no_tool_errors()),
            )
            return await evaluate_voice(sc)

    report = _run(body())
    run = report.runs[0]
    assert run.passed, [(a.name, a.detail) for a in run.assertions]
    # tool surfaced from the {result:{toolResponse:…}} envelope
    assert run.trace.tool_names() == ["take_photo"]
    # transcript recovered by STT (gateway sent none), tagged as such on the trace
    agents = run.trace.agent_turns()
    assert agents[0].content == "Do you want me to capture a photo?"
    assert agents[1].content == "Okay, I've taken the photo."
    assert agents[0].meta.get("transcript_source") == "stt"
    # audio actually round-tripped → voice metrics exist
    assert agents[0].meta["voice_metrics"]["time_to_first_audio_ms"] is not None


def test_gateway_without_stt_leaves_transcript_empty_but_keeps_tool():
    """Without an STT the gateway path yields no transcript (the gateway drops it) —
    but audio and tool calls still come through. Proves the transcript gap is real
    and STT is what closes it."""
    async def body():
        turns = [MockTurn(text="(capture)",
                          tool={"name": "take_photo", "session_ends": True},
                          latency_ms=20, audio_ms=120, audio_chunks=2)]
        async with MockGatewayServer(turns) as mock:
            sc = VoiceScenario(
                id="gateway/no-stt",
                transport_factory=_gateway_factory(mock.url),
                lines=["take a photo"], tts=ScriptedTTS(),
                sample_rate=16000, runs=1, lead_silence_s=0.0, trail_silence_s=0.0,
                stt=None,
                checks=lambda e: (e.tool_called("take_photo"),),
            )
            return await evaluate_voice(sc)

    report = _run(body())
    run = report.runs[0]
    agent = run.trace.agent_turns()[0]
    assert agent.content == ""                       # gateway carried no transcript
    assert run.trace.tool_names() == ["take_photo"]  # …but the tool still surfaced


def test_gateway_describe_scene_with_image_round_trip():
    """Vision over the gateway: agent requests a frame (toolResponse
    send_single_frame), Agentmark sends the JPEG as a requestType=9 whatsThis
    message, then STT recovers the spoken description."""
    async def body():
        turns = [
            MockTurn(text="(ask)", latency_ms=20, audio_ms=100, audio_chunks=2),
            MockTurn(request_frame="send_single_frame",
                     latency_ms=20, audio_ms=100, audio_chunks=2),
        ]
        async with MockGatewayServer(turns) as mock:
            mod = _load()
            suite = mod.build_suite(
                mock.url, transport_factory=_gateway_factory(mock.url),
                tts=ScriptedTTS(), sample_rate=16000, runs=1,
                stt=ScriptedSTT(["Do you want me to take a look?",
                                 "I can see a yellow square and a green circle."]))
            sc = next(s for s in suite if s.id == "voice/describe-scene-with-image")
            return await evaluate_voice(sc)

    report = _run(body())
    run = report.runs[0]
    frames = run.trace.meta.get("frames")
    assert frames and frames[0]["tool"] == "send_single_frame"
    assert frames[0]["described"] is True     # STT produced a description that turn
    assert any("yellow square" in (t.content or "")
               for t in run.trace.agent_turns())


def test_gateway_decodes_opus_audio_to_pcm():
    """When a deployed gateway streams Opus (its default), the transport decodes it
    to PCM so STT/metrics work. Round-trips one 20ms frame through a real Opus
    encoder → the transport's to_event. Skipped if opuslib/libopus is absent."""
    import pytest
    opuslib = pytest.importorskip("opuslib")
    from agentmark.voice_transport import EventKind

    rate = 24000
    samples = rate * 20 // 1000                       # 20ms mono @ 24kHz
    pcm_in = (b"\x00\x00" * samples)                  # silence PCM16
    enc = opuslib.Encoder(rate, 1, "audio")
    opus_frame = enc.encode(pcm_in, samples)          # bytes

    t = GatewayTransport("ws://x/", token="dummy")
    ev = t.to_event({"result": {"data": list(opus_frame),
                                 "mimeType": f"audio/opus;rate={rate}"}})
    assert ev.kind == EventKind.AUDIO
    assert ev.sample_rate == rate
    assert ev.audio_pcm and len(ev.audio_pcm) == len(pcm_in)   # decoded back to PCM16


def test_default_stt_backend_selection(monkeypatch):
    """AGENTMARK_STT_BACKEND picks the STT backend; neither construction loads a
    cloud client or a Whisper model (both are lazy), so this stays hermetic."""
    from agentmark.stt import GoogleCloudSTT, WhisperSTT, default_stt
    monkeypatch.setenv("AGENTMARK_STT_BACKEND", "whisper")
    assert isinstance(default_stt(), WhisperSTT)
    monkeypatch.setenv("AGENTMARK_STT_BACKEND", "google")
    assert isinstance(default_stt(), GoogleCloudSTT)


def test_build_suite_attaches_stt_to_every_scenario():
    """build_suite must thread the STT onto every scenario so the gateway path
    recovers transcripts everywhere, not just where it was wired by hand."""
    mod = _load()
    stt = ScriptedSTT([])
    suite = mod.build_suite("ws://localhost:8500/", stt=stt)
    assert suite and all(s.stt is stt for s in suite)
