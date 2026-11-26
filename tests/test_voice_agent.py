"""Phase 3 voice-loop tests: VoiceAgentAdapter ⇄ MockVoiceAgent over real WS.

All local, offline (ScriptedTTS). Async bodies are driven via asyncio.run so no
pytest-asyncio plugin is needed.
"""

import asyncio

from agentmark import ScriptedTTS, VoiceProfile, expect
from agentmark.audio import AudioBuffer
from agentmark.voice_mock import MockTurn, MockVoiceAgent
from agentmark.voice_transport import LiveStreamTransport
from agentmark.voice_agent import (
    VoiceAgentAdapter, VoiceScenario, evaluate_voice, voice_converse,
)
from examples.device_agent import asked_before_capture

import numpy as np


def _run(coro):
    return asyncio.run(coro)


def test_merge_transcript_cumulative_and_incremental():
    from agentmark.voice_agent import _merge_transcript

    # cumulative partials (each holds the full text so far) → keep the fuller text
    acc = ""
    for p in ["Hello", "Hello, how", "Hello, how are you today?"]:
        acc = _merge_transcript(acc, p)
    assert acc == "Hello, how are you today?"

    # incremental deltas → append
    acc = ""
    for p in ["Hello", ", how", " are you today?"]:
        acc = _merge_transcript(acc, p)
    assert acc == "Hello, how are you today?"

    # duplicate / repeated-tail pieces are ignored
    assert _merge_transcript("Hello there", "there") == "Hello there"
    assert _merge_transcript("Hello", "Hello") == "Hello"


def _tone(ms=300, rate=16000):
    n = int(rate * ms / 1000)
    t = np.arange(n) / rate
    return AudioBuffer(0.2 * np.sin(2 * np.pi * 220 * t), rate)


def test_adapter_waits_ready_and_gets_transcript_and_tool():
    async def body():
        script = [MockTurn(text="Do you want me to capture a photo?",
                           tool={"name": "take_photo", "arguments": {"intent": False}},
                           latency_ms=120, audio_ms=200, audio_chunks=3)]
        async with MockVoiceAgent(script) as agent:
            transport = LiveStreamTransport(agent.url, realtime=False)
            async with VoiceAgentAdapter(transport) as adapter:
                r = await adapter.say(_tone())
                return r
        return None

    r = _run(body())
    assert r.transcript.startswith("Do you want")
    assert [tc.name for tc in r.tool_calls] == ["take_photo"]
    assert r.tool_calls[0].arguments == {"intent": False}
    assert r.audio_bytes > 0
    assert r.output_sample_rate == 24000


def test_live_shape_confirmed_take_photo_is_captured():
    """End-to-end regression: the confirm-then-act flow in the REAL /live_stream tool
    shape. Turn 1 only asks (no function_response, like the live agent on
    intent=False); turn 2 fires ``take_photo()`` with session_ends and NO
    `arguments` key. The adapter must surface the tool call from `message` alone —
    the bug was that this exact payload was dropped to OTHER and never seen."""
    async def body():
        script = [
            MockTurn(text="Do you want me to take a photo?",   # ask — no tool
                     latency_ms=40, audio_ms=80),
            MockTurn(text="OK, I've taken a photo.",           # act — pure shape
                     tool={"name": "take_photo", "session_ends": True},
                     latency_ms=40, audio_ms=80),
        ]
        async with MockVoiceAgent(script) as agent:
            transport = LiveStreamTransport(agent.url, realtime=False)
            async with VoiceAgentAdapter(transport) as adapter:
                r1 = await adapter.say(_tone())
                r2 = await adapter.say(_tone())
                return r1, r2

    r1, r2 = _run(body())
    assert r1.tool_calls == []                               # asking fires nothing
    assert [tc.name for tc in r2.tool_calls] == ["take_photo"]
    # name came from `message`; the raw response (incl. session_ends) is preserved
    assert r2.tool_calls[0].arguments["session_ends"] is True
    assert r2.tool_calls[0].arguments["message"] == "take_photo()"


def test_latency_metric_reflects_mock_thinktime():
    async def body():
        script = [MockTurn(text="hi", latency_ms=300, audio_ms=100, audio_chunks=2)]
        async with MockVoiceAgent(script) as agent:
            transport = LiveStreamTransport(agent.url, realtime=False)
            async with VoiceAgentAdapter(transport) as adapter:
                return await adapter.say(_tone(ms=100))

    r = _run(body())
    # ~300ms configured think-time; allow generous scheduling slack
    assert r.metrics.response_latency_ms is not None
    assert 150 < r.metrics.response_latency_ms < 900
    assert r.metrics.agent_audio_ms and r.metrics.agent_audio_ms > 0


def test_dead_air_metric_captures_midturn_gap():
    async def body():
        script = [MockTurn(text="thinking", latency_ms=50, audio_ms=200,
                           audio_chunks=4, dead_air_ms=250)]
        async with MockVoiceAgent(script) as agent:
            transport = LiveStreamTransport(agent.url, realtime=False)
            async with VoiceAgentAdapter(transport) as adapter:
                return await adapter.say(_tone(ms=100))

    r = _run(body())
    assert r.metrics.max_dead_air_ms is not None
    assert r.metrics.max_dead_air_ms > 200   # the injected 250ms gap dominates


def test_interrupt_playback_sets_barge_in_flag():
    async def body():
        script = [MockTurn(text="stop", latency_ms=40, audio_ms=100,
                           audio_chunks=2, interrupt=True)]
        async with MockVoiceAgent(script) as agent:
            transport = LiveStreamTransport(agent.url, realtime=False)
            async with VoiceAgentAdapter(transport) as adapter:
                return await adapter.say(_tone(ms=80))

    r = _run(body())
    assert r.metrics.interrupted is True


def test_voice_converse_builds_trace_and_passes_text_assertions():
    async def body():
        script = [
            MockTurn(text="Do you want me to capture a photo?",
                     tool={"name": "take_photo", "arguments": {"intent": False}},
                     latency_ms=100, audio_ms=150, audio_chunks=2),
            MockTurn(text="Done — captured!",
                     tool={"name": "take_photo", "arguments": {"intent": True}},
                     latency_ms=100, audio_ms=150, audio_chunks=2),
        ]
        async with MockVoiceAgent(script) as agent:
            transport = LiveStreamTransport(agent.url, realtime=False)
            async with VoiceAgentAdapter(transport) as adapter:
                return await voice_converse(
                    adapter, lines=["take a photo of this", "yes"],
                    voice=VoiceProfile(), tts=ScriptedTTS())

    trace = _run(body())
    assert len(trace.agent_turns()) == 2
    # the SAME assertions the text loop uses run on the voice trace:
    e = expect(trace)
    e.tool_called("take_photo")
    e.custom(asked_before_capture, "asked before capturing")
    e.max_agent_latency_ms(2000)
    assert e.ok, [a for a in e.results if not a.passed]
    # voice metrics rode along on the trace
    assert trace.agent_turns()[0].latency_ms is not None
    assert trace.agent_turns()[0].meta["voice_metrics"]["agent_audio_ms"] > 0


def test_voice_scenario_n_run_pass_rate():
    """VoiceScenario runs N independent connections and reports a pass-rate,
    reusing the same ScenarioReport as the text loop."""
    async def body():
        script = [
            MockTurn(text="Do you want me to capture a photo?",
                     tool={"name": "take_photo", "arguments": {"intent": False}},
                     latency_ms=60, audio_ms=100, audio_chunks=2),
            MockTurn(text="Done — captured!",
                     tool={"name": "take_photo", "arguments": {"intent": True}},
                     latency_ms=60, audio_ms=100, audio_chunks=2),
        ]
        async with MockVoiceAgent(script) as agent:
            scenario = VoiceScenario(
                id="voice/photo-confirm",
                transport_factory=lambda: LiveStreamTransport(
                    agent.url, realtime=False),
                lines=["take a photo of this", "yes"],
                tts=ScriptedTTS(), lead_silence_s=0.0, trail_silence_s=0.0, runs=3,
                ready_timeout=5, turn_timeout=8,
                checks=lambda e: (e.tool_called("take_photo"),
                                  e.max_agent_latency_ms(3000)))
            return await evaluate_voice(scenario)

    report = _run(body())
    assert len(report.runs) == 3
    assert report.pass_rate == 1.0          # deterministic mock → all pass
    assert report.passed

