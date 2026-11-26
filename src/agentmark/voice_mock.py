"""A local mock of the voice agent — a WebSocket server that speaks the
real `/live_stream` protocol so we can build and test the VoiceAgentAdapter without
a live agent.

It is intentionally *not* intelligent (no real STT/LLM): its job is to exercise
the adapter, the trace plumbing, and the voice metrics. So its responses are
scripted, but its wire protocol and timing are faithful to production:

  server → client:  {"setupComplete":"true"}                 (RED→GREEN ready gate)
                    {"type":"model_response_update","text":...,"isFinal":true}
                    {"function_response":{"success":true,"message":"take_photo()",
                                          "session_ends":true}}   (tool call)
                    {"audioData":{"data":<b64 pcm>,"mimeType":"audio/pcm;rate=24000"}}
                    {"turnComplete":true}
                    {"type":"interrupt_playback"}             (barge-in, optional)

Tool calls follow the REAL /live_stream shape: the tool name lives in ``message``
(``"take_photo()"``, ``'make_call("Mohan","+91…")'``) — there is NO ``name`` key,
and confirmed camera tools set ``session_ends``. (The old mock invented a ``name``
key the live agent never sends, which hid a parser bug — see voice_transport.)
  client → server:  {"blob":{"mime_type":"audio/pcm;rate=16000","data":<b64 pcm>}}

End-of-user-turn is detected by a silence gap (mirroring VAD) — no special marker.
Configurable per-turn latency / audio length / mid-turn dead-air make the voice
metrics measurable and deterministic.
"""

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass, field
from typing import Callable, Optional, Union

READY_SIGNAL = {"setupComplete": "true"}


@dataclass
class MockTurn:
    """Describes how the mock agent responds to one user utterance."""
    text: str = ""
    # {"name": str, "arguments"?: dict, "session_ends"?: bool}. Emitted in the
    # live /live_stream shape (name encoded in `message`, no `name` key). `arguments`
    # is optional — the live camera tools omit it; provide it only when a test
    # needs to assert on structured args.
    tool: Optional[dict] = None
    latency_ms: float = 300.0         # think-time before first output
    audio_ms: float = 400.0           # length of agent speech
    audio_chunks: int = 4             # how many audioData messages to split it into
    dead_air_ms: float = 0.0          # extra silence injected mid-utterance
    interrupt: bool = False           # emit an interrupt_playback (barge-in)
    # Vision flow: emit this frame-request tool (e.g. "send_single_frame"), then
    # WAIT for the client to send a camera frame, then reply with the description
    # in ``post_image_text`` (or ``text``). Mirrors the real DESCRIBE_SCENE / take_photo
    # sequence: request frame → receive image → describe.
    request_frame: Optional[str] = None
    post_image_text: str = ""


Responder = Callable[[int, bytes], Optional[MockTurn]]


def from_list(turns: list) -> Responder:
    def responder(i: int, _pcm: bytes) -> Optional[MockTurn]:
        return turns[i] if i < len(turns) else None
    return responder


class MockVoiceAgent:
    def __init__(self, responder: Union[Responder, list],
                 host: str = "127.0.0.1", port: int = 0,
                 ready_delay_ms: float = 40.0, output_rate: int = 24000,
                 silence_ms: float = 150.0):
        self.responder = from_list(responder) if isinstance(responder, list) else responder
        self.host = host
        self._want_port = port
        self.ready_delay_ms = ready_delay_ms
        self.output_rate = output_rate
        self.silence_ms = silence_ms
        self._server = None
        self.port: Optional[int] = None

    @property
    def url(self) -> str:
        return f"ws://{self.host}:{self.port}/live_stream"

    async def start(self) -> "MockVoiceAgent":
        from websockets.asyncio.server import serve
        self._server = await serve(self._handle, self.host, self._want_port)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def stop(self) -> None:
        if self._server:
            self._server.close()
            await self._server.wait_closed()

    async def __aenter__(self):
        return await self.start()

    async def __aexit__(self, *exc):
        await self.stop()

    async def _handle(self, ws) -> None:
        from websockets.exceptions import ConnectionClosed

        await asyncio.sleep(self.ready_delay_ms / 1000.0)
        await ws.send(json.dumps(READY_SIGNAL))

        turn_index = 0
        buffer = bytearray()
        try:
            while True:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=self.silence_ms / 1000.0)
                except asyncio.TimeoutError:
                    if buffer:  # silence after speech → user turn ended
                        turn = self.responder(turn_index, bytes(buffer))
                        turn_index += 1
                        buffer = bytearray()
                        if turn is None:
                            continue
                        await self._respond(ws, turn)
                    continue

                try:
                    msg = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
                except (json.JSONDecodeError, ValueError):
                    continue  # non-JSON text (e.g. CLIENT_AUDIO_READY) — ignore
                blob = msg.get("blob") if isinstance(msg, dict) else None
                if blob and blob.get("mime_type", "").startswith("audio/pcm"):
                    data = blob.get("data", "")
                    # accept both encodings: base64 str, or Uint8Array-style {i: byte}
                    if isinstance(data, dict):
                        buffer += bytes(data.values())
                    else:
                        buffer += base64.b64decode(data)
        except ConnectionClosed:
            pass

    async def _await_image(self, ws, timeout: float = 8.0) -> Optional[bytes]:
        """Receive frames until an image blob arrives (skipping stray audio), or
        None on timeout/close. The client sends the JPEG as one blob message."""
        from websockets.exceptions import ConnectionClosed
        for _ in range(200):
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
            except (asyncio.TimeoutError, ConnectionClosed):
                return None
            try:
                msg = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
            except (json.JSONDecodeError, ValueError):
                continue
            blob = msg.get("blob") if isinstance(msg, dict) else None
            if blob and str(blob.get("mime_type", "")).startswith("image/"):
                data = blob.get("data", "")
                return (bytes(data.values()) if isinstance(data, dict)
                        else base64.b64decode(data))
        return None

    async def _respond(self, ws, turn: MockTurn) -> None:
        await asyncio.sleep(turn.latency_ms / 1000.0)

        if turn.interrupt:
            await ws.send(json.dumps({"type": "interrupt_playback"}))

        if turn.request_frame:
            # Ask for a camera frame (live wire shape: name encoded in `message`),
            # wait for it, then describe it — the reality-loop vision path.
            await ws.send(json.dumps({"function_response": {
                "success": True, "message": f"{turn.request_frame}()"}}))
            # Faithful to the live agent: a PREMATURE turn_complete lands right
            # after the frame request, BEFORE the description. The adapter must
            # ignore it (no real content yet) and keep collecting.
            await ws.send(json.dumps({"turnComplete": True}))
            await self._await_image(ws)
            desc = turn.post_image_text or turn.text
            if desc:
                await ws.send(json.dumps({"type": "model_response_update",
                                          "id": "m1", "text": desc,
                                          "sender": "model", "isFinal": True}))
            await self._finish_audio(ws, turn)
            return

        if turn.text:
            await ws.send(json.dumps({"type": "model_response_update", "id": "m1",
                                      "text": turn.text, "sender": "model",
                                      "isFinal": True}))
        if turn.tool:
            # Faithful /live_stream shape: name is encoded in `message` (NOT a `name`
            # key); confirmed camera tools set session_ends. `arguments` is only
            # included when the test supplies them (the live agent omits it).
            targs = turn.tool.get("arguments", {})
            argstr = ", ".join(json.dumps(v) if isinstance(v, str) else str(v)
                               for v in targs.values())
            fr = {"success": True, "message": f"{turn.tool.get('name')}({argstr})"}
            if targs:
                fr["arguments"] = targs
            if turn.tool.get("session_ends"):
                fr["session_ends"] = True
            await ws.send(json.dumps({"function_response": fr}))

        await self._finish_audio(ws, turn)

    async def _finish_audio(self, ws, turn: MockTurn) -> None:
        # split the agent's speech into chunks, optionally with a mid-turn gap
        n = max(1, turn.audio_chunks)
        samples_per_chunk = int(self.output_rate * (turn.audio_ms / 1000.0) / n)
        chunk_b64 = base64.b64encode(bytes(2 * samples_per_chunk)).decode()
        gap_s = (turn.audio_ms / 1000.0) / n
        for c in range(n):
            await ws.send(json.dumps({"audioData": {
                "data": chunk_b64, "mimeType": f"audio/pcm;rate={self.output_rate}"}}))
            if c == 0 and turn.dead_air_ms:
                await asyncio.sleep(turn.dead_air_ms / 1000.0)
            await asyncio.sleep(gap_s)

        await ws.send(json.dumps({"turnComplete": True}))


def _decode_client_bytes(data) -> bytes:
    """Decode inbound client audio/image `data` in any of the shapes a client may
    send: a numeric array (the gateway path), a base64 string, or an index-map
    Uint8Array ({i: byte})."""
    if isinstance(data, list):
        return bytes(bytearray(data))
    if isinstance(data, dict):
        return bytes(data.values())
    if isinstance(data, str):
        return base64.b64decode(data)
    return b""


class MockGatewayServer:
    """A local mock of the **voice gateway's client-facing protocol** — the
    counterpart of ``MockVoiceAgent`` for ``GatewayTransport``.

    Faithful to the real gateway in the ways that matter to a test:
      * every server→client message is wrapped in a ``{"result":{…}}`` envelope;
      * the ready gate is ``{"result":{"setupComplete":true}}`` (no CLIENT_AUDIO_READY);
      * agent speech goes out as PCM base64 (``CONVERT_PCM_TO_OPUS_FOR_CLIENT=false``);
      * tool calls surface as ``result.toolResponse`` (name encoded in ``message``);
      * **no transcript is ever sent** — the gateway drops the host agent's text, so
        the caller must STT the audio. Reuses ``MockTurn`` (``text`` /
        ``post_image_text`` are what the audio "says", recovered by a ScriptedSTT
        in tests, not sent on the wire).

    Inbound audio/image arrive as ``{data:[…], mimeType, requestType}``; end-of-user
    -turn is a silence gap (VAD-sim), as with ``MockVoiceAgent``."""

    def __init__(self, responder: Union[Responder, list],
                 host: str = "127.0.0.1", port: int = 0,
                 ready_delay_ms: float = 40.0, output_rate: int = 24000,
                 silence_ms: float = 150.0):
        self.responder = from_list(responder) if isinstance(responder, list) else responder
        self.host = host
        self._want_port = port
        self.ready_delay_ms = ready_delay_ms
        self.output_rate = output_rate
        self.silence_ms = silence_ms
        self._server = None
        self.port: Optional[int] = None

    @property
    def url(self) -> str:
        return f"ws://{self.host}:{self.port}/"

    async def start(self) -> "MockGatewayServer":
        from websockets.asyncio.server import serve
        self._server = await serve(self._handle, self.host, self._want_port)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def stop(self) -> None:
        if self._server:
            self._server.close()
            await self._server.wait_closed()

    async def __aenter__(self):
        return await self.start()

    async def __aexit__(self, *exc):
        await self.stop()

    async def _handle(self, ws) -> None:
        from websockets.exceptions import ConnectionClosed

        await asyncio.sleep(self.ready_delay_ms / 1000.0)
        await ws.send(json.dumps({"result": {"setupComplete": True}}))

        turn_index = 0
        buffer = bytearray()
        try:
            while True:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=self.silence_ms / 1000.0)
                except asyncio.TimeoutError:
                    if buffer:  # silence after speech → user turn ended
                        turn = self.responder(turn_index, bytes(buffer))
                        turn_index += 1
                        buffer = bytearray()
                        if turn is None:
                            continue
                        await self._respond(ws, turn)
                    continue

                try:
                    msg = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
                except (json.JSONDecodeError, ValueError):
                    continue
                if isinstance(msg, dict) and \
                        str(msg.get("mimeType", "")).startswith("audio/pcm"):
                    buffer += _decode_client_bytes(msg.get("data", []))
        except ConnectionClosed:
            pass

    async def _await_image(self, ws, timeout: float = 8.0) -> Optional[bytes]:
        from websockets.exceptions import ConnectionClosed
        for _ in range(200):
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
            except (asyncio.TimeoutError, ConnectionClosed):
                return None
            try:
                msg = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(msg, dict) and \
                    str(msg.get("mimeType", "")).startswith("image/"):
                return _decode_client_bytes(msg.get("data", []))
        return None

    async def _respond(self, ws, turn: MockTurn) -> None:
        await asyncio.sleep(turn.latency_ms / 1000.0)

        if turn.interrupt:
            await ws.send(json.dumps({"result": {"interrupted": True}}))

        if turn.request_frame:
            await ws.send(json.dumps({"result": {"toolResponse": {
                "success": True, "message": f"{turn.request_frame}()"},
                "isFunctionCalled": True}}))
            # Premature turn_complete before the description — same as live.
            await ws.send(json.dumps({"result": {"turnComplete": True}}))
            await self._await_image(ws)
            await self._finish_audio(ws, turn)
            return

        if turn.tool:
            targs = turn.tool.get("arguments", {})
            argstr = ", ".join(json.dumps(v) if isinstance(v, str) else str(v)
                               for v in targs.values())
            tr = {"success": True, "message": f"{turn.tool.get('name')}({argstr})"}
            if targs:
                tr["arguments"] = targs
            if turn.tool.get("session_ends"):
                tr["session_ends"] = True
            await ws.send(json.dumps({"result": {"toolResponse": tr,
                                                 "isFunctionCalled": True}}))

        await self._finish_audio(ws, turn)

    async def _finish_audio(self, ws, turn: MockTurn) -> None:
        # No transcript on the gateway path — only audio. Emit PCM base64 (gateway
        # configured with CONVERT_PCM_TO_OPUS_FOR_CLIENT=false).
        n = max(1, turn.audio_chunks)
        samples_per_chunk = int(self.output_rate * (turn.audio_ms / 1000.0) / n)
        chunk_b64 = base64.b64encode(bytes(2 * samples_per_chunk)).decode()
        gap_s = (turn.audio_ms / 1000.0) / n
        for c in range(n):
            await ws.send(json.dumps({"result": {
                "data": chunk_b64,
                "mimeType": f"audio/pcm;rate={self.output_rate}"}}))
            if c == 0 and turn.dead_air_ms:
                await asyncio.sleep(turn.dead_air_ms / 1000.0)
            await asyncio.sleep(gap_s)

        await ws.send(json.dumps({"result": {"turnComplete": True}}))
