"""Transport-abstraction tests — protocol↔normalized-event translation (offline).

Proves (a) the voice reference transport maps its wire protocol to normalized
events, and (b) a totally different protocol can be adapted via
GenericWebSocketTransport with zero subclassing — the adoptability guarantee.
"""

import base64

from agentmark.voice_transport import (
    AgentEvent, EventKind, GenericWebSocketTransport, LiveStreamTransport,
)


def test_runlive_transport_normalizes_every_message_kind():
    t = LiveStreamTransport()

    assert t.to_event({"setupComplete": "true"}).kind == EventKind.READY
    assert t.to_event({"signal": "server_ready"}).kind == EventKind.READY

    ev = t.to_event({"type": "model_response_update", "text": "hi", "isFinal": True})
    assert ev.kind == EventKind.TRANSCRIPT and ev.text == "hi" and ev.is_final

    ev = t.to_event({"function_response": {"name": "take_photo",
                                           "arguments": {"intent": False}}})
    assert ev.kind == EventKind.TOOL_CALL
    assert ev.tool.name == "take_photo" and ev.tool.arguments == {"intent": False}

    # REAL /live_stream tool shape: NO `name` key — the callable name is inside
    # `message`, with success/session_ends alongside. Regression for the bug where
    # confirmed camera tools were silently dropped to OTHER (invisible to asserts).
    ev = t.to_event({"function_response": {"success": True,
                                           "message": "take_photo()",
                                           "session_ends": True}})
    assert ev.kind == EventKind.TOOL_CALL and ev.tool.name == "take_photo"
    assert ev.tool.arguments["session_ends"] is True      # raw response preserved

    ev = t.to_event({"function_response": {"success": True,
                                           "message": 'make_call("Mohan", "+91123")'}})
    assert ev.kind == EventKind.TOOL_CALL and ev.tool.name == "make_call"

    # a function_response with neither a name nor a callable message is NOT a tool
    assert t.to_event({"function_response": {"success": True,
                                             "message": "ok"}}).kind == EventKind.OTHER

    ev = t.to_event({"audioData": {"data": base64.b64encode(b"\x00\x00" * 10).decode(),
                                   "mimeType": "audio/pcm;rate=24000"}})
    assert ev.kind == EventKind.AUDIO and ev.sample_rate == 24000 and ev.audio_bytes == 20

    assert t.to_event({"type": "interrupt_playback"}).kind == EventKind.INTERRUPT
    assert t.to_event({"turnComplete": True}).kind == EventKind.TURN_COMPLETE
    assert t.to_event({"type": "metric"}).kind == EventKind.METRIC
    assert t.to_event({"weird": 1}).kind == EventKind.OTHER


def test_runlive_audio_message_is_uint8array_map():
    # /live_stream expects data as a JSON-serialized Uint8Array ({index: byte}),
    # not base64 — the handler does bytes(list(data.values())).
    t = LiveStreamTransport()
    msg = t.audio_message(b"\x01\x02\x03\x04", 16000)
    assert msg["blob"]["mime_type"] == "audio/pcm;rate=16000"
    assert msg["blob"]["data"] == {"0": 1, "1": 2, "2": 3, "3": 4}
    assert bytes(msg["blob"]["data"].values()) == b"\x01\x02\x03\x04"


def test_runlive_parses_live_audio_data_snake_case():
    t = LiveStreamTransport()
    ev = t.to_event({"audio_data": {"data": base64.b64encode(b"\x00" * 8).decode()}})
    assert ev.kind == EventKind.AUDIO and ev.audio_bytes == 8


def test_generic_transport_adapts_a_foreign_protocol_without_subclassing():
    # a made-up agent protocol
    def build_audio(chunk_b64, rate):
        return {"event": "media", "payload": chunk_b64, "rate": rate}

    def parse(msg):
        e = msg.get("event")
        if e == "session.ready":
            return AgentEvent(EventKind.READY)
        if e == "response.text":
            return AgentEvent(EventKind.TRANSCRIPT, text=msg["text"], is_final=True)
        if e == "response.done":
            return AgentEvent(EventKind.TURN_COMPLETE)
        return AgentEvent(EventKind.OTHER)

    t = GenericWebSocketTransport("ws://example/agent",
                                  audio_builder=build_audio, event_parser=parse)

    assert t.audio_message(b"\x00\x00", 16000) == {
        "event": "media", "payload": base64.b64encode(b"\x00\x00").decode(), "rate": 16000}
    assert t.to_event({"event": "session.ready"}).kind == EventKind.READY
    ev = t.to_event({"event": "response.text", "text": "hello there"})
    assert ev.kind == EventKind.TRANSCRIPT and ev.text == "hello there"
    assert t.to_event({"event": "response.done"}).kind == EventKind.TURN_COMPLETE
