"""Voice-chat driver: verify the type → speech → agent → capture loop offline.

Uses the MockVoiceAgent (real /live_stream protocol) + ScriptedTTS so no cloud/creds
are needed, and asserts that typed lines are streamed as audio and the agent's
transcript + TOOL CALLS + voice metrics are captured into the trace.

Async bodies run via asyncio.run (no pytest-asyncio plugin), matching the other
voice tests.
"""

from __future__ import annotations

import asyncio

from agentmark.tts import ScriptedTTS, VoiceProfile
from agentmark.audio import NoiseConfig
from agentmark.trace import Role
from agentmark.voice_chat import chat
from agentmark.voice_mock import MockVoiceAgent, MockTurn
from agentmark.voice_transport import LiveStreamTransport


def _run(coro):
    return asyncio.run(coro)


def test_typed_line_becomes_audio_and_captures_tool_calls():
    async def body():
        turns = [
            MockTurn(text="Sure, how can I help?", latency_ms=50, audio_ms=100),
            MockTurn(text="Okay, capturing a photo.",
                     tool={"name": "take_photo", "arguments": {"intent": True}},
                     latency_ms=50, audio_ms=100),
        ]
        seen = []
        async with MockVoiceAgent(turns) as mock:
            transport = LiveStreamTransport(mock.url, realtime=False)
            trace = await chat(
                transport=transport,
                lines=["hi there", "take a photo of this"],
                tts=ScriptedTTS(),                                # offline TTS
                voice=VoiceProfile(name="en-IN-Neural2-A"),
                noise=NoiseConfig(kind="telephony", snr_db=15),   # realism knob
                sample_rate=8000,
                ready_timeout=5, turn_timeout=8,
                on_turn=lambda line, r: seen.append((line, r)),
                echo=False,
            )
        return trace, seen

    trace, seen = _run(body())

    roles = [t.role for t in trace.turns]
    assert roles == [Role.USER, Role.AGENT, Role.USER, Role.AGENT]
    assert trace.user_turns()[0].content == "hi there"
    # the caller audio was actually rendered (duration recorded on the USER turn)
    assert trace.user_turns()[0].audio["sample_rate"] == 8000
    assert trace.user_turns()[0].audio["duration_ms"] > 0

    # the agent's TOOL CALL was captured from the /live_stream function_response
    assert trace.tool_names() == ["take_photo"]
    assert trace.tool_calls()[0].arguments == {"intent": True}

    # voice metrics were measured on the agent turns
    agent_meta = trace.agent_turns()[1].meta["voice_metrics"]
    assert agent_meta["response_latency_ms"] is not None
    assert len(seen) == 2


def test_quit_command_ends_session():
    async def body():
        async with MockVoiceAgent(
                [MockTurn(text="hello", latency_ms=20, audio_ms=50)]) as mock:
            transport = LiveStreamTransport(mock.url, realtime=False)
            return await chat(transport=transport,
                              lines=["hi", "/quit", "ignored"],
                              tts=ScriptedTTS(), ready_timeout=5, turn_timeout=8,
                              echo=False)

    trace = _run(body())
    # only the first line ran; /quit stopped before the third
    assert [t.content for t in trace.user_turns()] == ["hi"]
