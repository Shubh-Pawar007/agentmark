"""Voice test suite — the file a QA edits.

Define one `VoiceScenario` per behaviour you want to guard. Each scenario speaks
its `lines` to a real voice agent over the agent's own WebSocket transport,
records the reply (transcript + audio + timing) into a ConversationTrace, and
grades it with `checks` (deterministic) and/or an optional LLM judge.

Voice agents are stochastic, so every scenario runs N times (`runs=`) and the
result is a *pass-rate*, not a single coin flip.

Run it in CI with the sibling `run_voice_ci.py`; iterate locally with:
    python examples/ci/run_voice_ci.py
"""
from __future__ import annotations

from agentmark import VoiceProfile                      # NoiseConfig also here if wanted
from agentmark.voice_transport import LiveStreamTransport
from agentmark.voice_agent import VoiceScenario

# --------------------------------------------------------------------------- #
# 1. Point at the agent-under-test.                                           #
#    Override with the AGENT_WS_URL env var in CI (see run_voice_ci.py).      #
# --------------------------------------------------------------------------- #
import os

AGENT_WS_URL = os.environ.get("AGENT_WS_URL", "ws://localhost:2015/live_stream")


# --------------------------------------------------------------------------- #
# 2. Reusable checks. Every check reads the recorded trace — the same         #
#    assertion API used for text scenarios works on voice traces too.         #
# --------------------------------------------------------------------------- #
def got_response(trace) -> bool:
    """Agent produced *some* reply this run (transcript text or audio)."""
    return any(
        t.content or (t.audio and t.audio.get("agent_audio_ms"))
        for t in trace.agent_turns()
    )


def responsive_checks(e) -> None:
    """Baseline conversational-health checks."""
    e.custom(got_response, "agent produced a response")
    e.max_agent_latency_ms(1500)          # first output within 1.5s of user audio end
    # --- more you can assert on a voice trace ---
    # e.tool_called("take_photo")                       # tool-call verification
    # e.tool_call_order(["resolve_contact", "initiate_call"])
    # e.agent_does_not_say(r"(?i)as an ai")             # forbidden phrasing
    # e.tool_not_called_with("route_directive",  # guardrail
    #                        {"directive_code": "DESCRIBE_77"})


# --------------------------------------------------------------------------- #
# 3. The suite. Add a VoiceScenario per behaviour.                            #
#    `transport_factory` is a *factory* (not an instance) so each of the N    #
#    runs gets a FRESH session/connection — that is what makes the pass-rate  #
#    meaningful.                                                              #
# --------------------------------------------------------------------------- #
SUITE = [
    VoiceScenario(
        id="device/describe-scene",
        description="Responds to 'what do you see' within a latency budget.",
        transport_factory=lambda: LiveStreamTransport(
            AGENT_WS_URL, user_id="qa-bot", realtime=True),
        lines=["Hey, what do you see in front of me right now?"],
        voice=VoiceProfile(name="en-IN-Neural2-A"),
        checks=responsive_checks,
        runs=5,                            # 5 runs → real pass-rate distribution
        # noise=NoiseConfig(kind="telephony", snr_db=18),   # optional realism
    ),
    # Add more scenarios here — e.g. a confirm-then-act flow:
    # VoiceScenario(
    #     id="device/photo-confirm",
    #     transport_factory=lambda: LiveStreamTransport(
    #         AGENT_WS_URL, user_id="qa-bot", realtime=True),
    #     lines=["Take a photo of this.", "Yes, go ahead."],
    #     checks=lambda e: e.tool_called("take_photo", args_contains={"intent": True}),
    #     runs=5,
    # ),
]

# Fail the pipeline if any scenario drops below this pass-rate (0.0–1.0).
MIN_PASS_RATE = 0.8


# --------------------------------------------------------------------------- #
# Adapting a NON-voice agent (Vapi / Retell / your own JSON-WS protocol)?   #
# Swap the transport_factory for a GenericWebSocketTransport — no subclassing: #
#                                                                             #
#   from agentmark.voice_transport import (                                    #
#       GenericWebSocketTransport, AgentEvent, EventKind)                     #
#                                                                             #
#   def build_audio(chunk_b64, sample_rate):        # outbound audio frame    #
#       return {"type": "audio", "data": chunk_b64, "rate": sample_rate}      #
#                                                                             #
#   def parse_event(msg):                            # inbound → AgentEvent    #
#       if msg.get("type") == "ready":                                        #
#           return AgentEvent(EventKind.READY)                                #
#       if msg.get("type") == "transcript":                                   #
#           return AgentEvent(EventKind.TRANSCRIPT, text=msg["text"],         #
#                             is_final=msg.get("final", True))                #
#       return AgentEvent(EventKind.OTHER)                                    #
#                                                                             #
#   transport_factory=lambda: GenericWebSocketTransport(                      #
#       AGENT_WS_URL, audio_builder=build_audio, event_parser=parse_event)    #
# --------------------------------------------------------------------------- #
