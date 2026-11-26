"""Voice transport abstraction — the pluggable boundary that makes Agentmark
adoptable across voice stacks.

The eval engine, trace, metrics, and assertions only ever see **normalized
events** (`AgentEvent`). A `VoiceTransport` translates one agent's wire protocol
into those events (and encodes outgoing audio into that protocol). Point Agentmark
at Vapi, Retell, LiveKit, Pipecat, Twilio Media Streams, OpenAI Realtime, Gemini
Live, or a bespoke socket by writing (or configuring) a transport — nothing in
the core changes.

Ship a transport by either:
  * subclassing ``WebSocketJSONTransport`` and overriding ``audio_message`` +
    ``to_event`` (see ``LiveStreamTransport`` for a reference), or
  * using ``GenericWebSocketTransport`` with two callables — no subclass needed.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional

from .trace import ToolCall


class EventKind(str, Enum):
    READY = "ready"                 # agent finished setup / is listening
    TRANSCRIPT = "transcript"       # agent's output text (partial or final)
    TOOL_CALL = "tool_call"         # agent invoked a tool
    AUDIO = "audio"                 # a chunk of agent speech
    TURN_COMPLETE = "turn_complete" # agent finished its turn
    INTERRUPT = "interrupt"         # barge-in / playback interrupted
    METRIC = "metric"               # transport telemetry (ignored by the engine)
    CLOSED = "closed"               # connection closed
    OTHER = "other"                 # anything not mapped


@dataclass
class AgentEvent:
    """Protocol-independent event the eval engine consumes."""
    kind: EventKind
    text: str = ""
    is_final: bool = False
    tool: Optional[ToolCall] = None
    audio_bytes: int = 0
    audio_pcm: bytes = b""            # decoded PCM16 for this chunk (for capture)
    sample_rate: Optional[int] = None
    raw: dict = field(default_factory=dict)


class VoiceTransport(ABC):
    """Connect to one voice agent, stream caller audio, yield normalized events."""

    has_ready_gate: bool = True     # does the agent signal READY before audio?
    provides_transcript: bool = True  # does the wire carry the agent's text? If
                                      # False (e.g. the gateway, which forwards only
                                      # audio to the client), the caller must STT
                                      # the returned audio to recover a transcript.

    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def send_audio(self, pcm: bytes, sample_rate: int) -> None: ...

    async def send_image(self, jpeg: bytes, image_path: Optional[str] = None) -> None:
        """Send one camera frame (JPEG) to the agent. Default no-op: transports
        whose agent has no vision path simply ignore it. Override to encode the
        frame into the wire protocol (see ``WebSocketJSONTransport``)."""
        return

    async def after_ready(self) -> None:
        """Called once the READY event is seen, before audio is streamed.
        Override to send any post-setup handshake the agent expects."""
        return

    async def end_user_turn(self) -> None:
        """Signal end-of-utterance. Default no-op (agent uses server-side VAD).
        Override for protocols with an explicit commit (e.g. OpenAI Realtime)."""
        return

    @abstractmethod
    async def recv_event(self, timeout: float) -> Optional[AgentEvent]:
        """Next normalized event, or None if nothing arrived within `timeout`."""

    @abstractmethod
    async def close(self) -> None: ...


class WebSocketJSONTransport(VoiceTransport):
    """Base for JSON-over-WebSocket agents. Handles connect/close, audio framing,
    and pacing; subclasses define the wire↔event translation."""

    def __init__(self, url: str, *, input_rate: int = 16000, chunk_ms: int = 20,
                 realtime: bool = True, headers: Optional[dict] = None):
        self.url = url
        self.input_rate = input_rate
        self.chunk_ms = chunk_ms
        self.realtime = realtime
        self.headers = headers or {}
        self._ws = None

    async def connect(self) -> None:
        from websockets.asyncio.client import connect
        self._ws = await connect(self.url, max_size=None,
                                 additional_headers=self.headers)

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None

    async def send_audio(self, pcm: bytes, sample_rate: int) -> None:
        frame = int(self.input_rate * self.chunk_ms / 1000) * 2
        for i in range(0, len(pcm), frame):
            msg = self.audio_message(pcm[i:i + frame], sample_rate)
            await self._ws.send(json.dumps(msg))
            if self.realtime:
                await asyncio.sleep(self.chunk_ms / 1000.0)

    async def send_image(self, jpeg: bytes, image_path: Optional[str] = None) -> None:
        if self._ws is None:
            return
        await self._ws.send(json.dumps(self.image_message(jpeg, image_path)))

    async def recv_event(self, timeout: float) -> Optional[AgentEvent]:
        from websockets.exceptions import ConnectionClosed
        try:
            raw = await asyncio.wait_for(self._ws.recv(), timeout=timeout)
        except asyncio.TimeoutError:
            return None
        except ConnectionClosed:
            return AgentEvent(EventKind.CLOSED)
        return self.to_event(_loads(raw))

    # -- extension points -----------------------------------------------------
    def audio_message(self, chunk: bytes, sample_rate: int) -> dict:
        raise NotImplementedError

    def image_message(self, jpeg: bytes, image_path: Optional[str] = None) -> dict:
        raise NotImplementedError

    def to_event(self, msg: dict) -> AgentEvent:
        raise NotImplementedError


class LiveStreamTransport(WebSocketJSONTransport):
    """Reference transport for the voice agent's `/live_stream` protocol."""

    # /live_stream hard-requires this full set of query params (the device client
    # / gateway supplies them from the user profile). Sensible defaults let a test
    # connect with just a user_id; override any via `params`.
    DEFAULT_PARAMS = {
        "timezone": "Asia/Kolkata", "lat": "12.97", "long": "77.59",
        "user_name": "Agentmark", "gender": "neutral",
        "ai_language": "en", "ai_voice": "Zephyr",
    }

    def __init__(self, url: str = "ws://localhost:2005/live_stream", *,
                 user_id: str = "agentmark_tester", session_id: Optional[str] = None,
                 params: Optional[dict] = None, **kw):
        import uuid
        from urllib.parse import urlencode
        q = dict(self.DEFAULT_PARAMS)
        q.update(params or {})
        q["user_id"] = user_id
        q["session_id"] = session_id or str(uuid.uuid4())
        url += ("&" if "?" in url else "?") + urlencode(q)
        super().__init__(url, **kw)
        self._out_rate = None

    async def after_ready(self) -> None:
        # The agent arms audio processing only after this text signal.
        await self._ws.send("CLIENT_AUDIO_READY")

    def audio_message(self, chunk: bytes, sample_rate: int) -> dict:
        # Inbound audio is a JSON-serialized Uint8Array ({index: byte}), NOT
        # base64 — this is what the /live_stream handler decodes.
        return {"blob": {"mime_type": f"audio/pcm;rate={sample_rate}",
                         "data": {str(i): b for i, b in enumerate(chunk)}}}

    def image_message(self, jpeg: bytes, image_path: Optional[str] = None) -> dict:
        # A camera frame for the DESCRIBE_SCENE / take-a-photo "describe this" flow.
        #
        # IMPORTANT: this is NOT the `blob` path. A `blob` with mime image/jpeg is
        # forwarded to Gemini as raw realtime *video* (send_realtime_input) and is
        # NOT associated with the pending vision tool call — so the agent replies
        # "sorry, I couldn't see anything". The single frame the agent asked for
        # must instead arrive as a client "text" request that the handler turns
        # into a FunctionResponse tied to the tool-call id (the whats_this /
        # image_understanding path in host input handler). That
        # branch is any requestType != 18, and reads `data` (index-map Uint8Array),
        # `mimeType` (camelCase here), and `imagePath`.
        return {"type": "text", "request": {
            "requestType": 77,                 # any non-18 → image_understanding
            "mimeType": "image/jpeg",
            "data": {str(i): b for i, b in enumerate(jpeg)},
            "imagePath": image_path or "agentmark_frame.jpg",
        }}

    def to_event(self, msg: dict) -> AgentEvent:
        t = msg.get("type")
        if str(msg.get("setupComplete", "")).lower() == "true" or \
                msg.get("signal") == "server_ready":
            return AgentEvent(EventKind.READY, raw=msg)
        if t == "model_response_update":
            return AgentEvent(EventKind.TRANSCRIPT, text=msg.get("text", ""),
                              is_final=bool(msg.get("isFinal") or msg.get("is_final")),
                              raw=msg)
        if "function_response" in msg:
            fr = msg["function_response"] or {}
            name = fr.get("name")
            # Live /live_stream tools DON'T send a `name` — the tool name is encoded
            # in `message`, e.g. {"success":true,"message":"take_photo()",
            # "session_ends":true} or 'make_call("Mohan","+91…")'. Pull the callable
            # name out so a confirmed take_photo/start_video/initiate_call is
            # actually visible to assertions instead of silently dropped to OTHER.
            if not name and isinstance(fr.get("message"), str):
                m = re.match(r"\s*([A-Za-z_]\w*)\s*\(", fr["message"])
                if m:
                    name = m.group(1)
            if name:
                # Prefer structured args when the agent sends them; otherwise
                # expose the raw response (success/message/session_ends) so nothing
                # is lost — the live camera tools carry no separate `arguments`.
                args = fr["arguments"] if isinstance(fr.get("arguments"), dict) \
                    else {k: v for k, v in fr.items() if k != "name"}
                return AgentEvent(EventKind.TOOL_CALL, raw=msg,
                                  tool=ToolCall(name=name, arguments=args))
            return AgentEvent(EventKind.OTHER, raw=msg)
        # agent speech: `audio_data` (live /live_stream) or `audioData` (mock)
        ad = msg.get("audio_data") or msg.get("audioData")
        if ad:
            data = ad.get("data", "") if isinstance(ad, dict) else ""
            rate = _rate_of(ad.get("mimeType", "")) if isinstance(ad, dict) else None
            pcm = base64.b64decode(data) if data else b""
            return AgentEvent(EventKind.AUDIO, raw=msg,
                              audio_bytes=len(pcm), audio_pcm=pcm,
                              sample_rate=rate or self._out_rate)
        if t == "gemini_playback_state" and msg.get("sample_rate"):
            self._out_rate = msg["sample_rate"]        # remember for AUDIO events
            return AgentEvent(EventKind.OTHER, raw=msg)
        if t in ("interrupt_playback", "interrupted") or msg.get("interrupted"):
            return AgentEvent(EventKind.INTERRUPT, raw=msg)
        if msg.get("turnComplete") or msg.get("turn_complete"):
            return AgentEvent(EventKind.TURN_COMPLETE, raw=msg)
        if t == "metric":
            return AgentEvent(EventKind.METRIC, raw=msg)
        return AgentEvent(EventKind.OTHER, raw=msg)


class GatewayTransport(WebSocketJSONTransport):
    """Client-facing transport for the **voice gateway** (`gateway_server`,
    default :8500) — the path a real device client actually takes.

    The gateway is a bidirectional relay in front of the host's `/live_stream`, but its
    *client-facing* protocol differs from talking to the host directly (see
    ``LiveStreamTransport``):

      * **Auth**: it validates ``token`` (an SSO access JWT) via
        ``GET /api/v2/auth/get-profile`` at the WS upgrade and derives the user's
        profile (name/gender/voice/language) itself — so the client only supplies
        ``client_id``, ``token``, ``timezone``, ``voice_character`` (m|f), ``lat``,
        ``lon`` and ``requestType`` (1 = host agent). ``x-transaction-id`` (header)
        becomes the upstream session id.
      * **Ready gate**: the gateway sends ``{"result":{"setupComplete":true}}`` — and
        there is **no** ``CLIENT_AUDIO_READY`` handshake. The host buffers early
        audio (🔴) and flushes it once Gemini is ready (🟢), which ``setupComplete``
        announces, so we simply stream audio after the gate.
      * **Inbound audio**: a top-level ``{"data":[…byte ints…],"mimeType":
        "audio/pcm;rate=16000","requestType":1}`` (the gateway re-frames it into the
        host's blob). ``data`` MUST be a JSON number array — the gateway does
        ``new Uint8Array(data)`` (a base64 string would decode to garbage). The
        gateway also accepts Opus, but PCM keeps this transport dependency-free.
      * **Inbound image**: the "what's this / describe-scene" frame is a
        ``requestType:9`` (whatsThis) message ``{"data":[…jpeg…],
        "mimeType":"image/jpeg","requestType":9,"imagePath":…}``.
      * **Outbound**: everything is wrapped in a ``{"result":{…}}`` envelope, and
        the gateway does **not** forward the agent's transcript for the host agent —
        only audio (``data``+``mimeType``), ``toolResponse``, ``turnComplete``,
        ``interrupted``, ``setupComplete``. Hence ``provides_transcript = False``:
        recover the transcript by running STT on the captured audio.

    Audio out: PCM base64 when the gateway runs with
    ``CONVERT_PCM_TO_OPUS_FOR_CLIENT=false`` (simplest — no extra deps). Otherwise
    the gateway streams **Opus** (its default, one packet per message), which this
    transport decodes to PCM via ``opuslib`` (needs the system ``libopus``) so STT
    and the full assertion suite work against any deployed gateway. If opuslib/libopus
    is unavailable it warns once and falls back to chunk-timing metrics only.
    """

    provides_transcript = False

    DEFAULT_PARAMS = {
        "timezone": "Asia/Kolkata", "lat": "12.97", "lon": "77.59",
        "voice_character": "m",
    }

    def __init__(self, url: str = "ws://localhost:8500/", *,
                 token: str, client_id: str = "agentmark_tester",
                 session_id: Optional[str] = None, request_type: int = 1,
                 params: Optional[dict] = None, headers: Optional[dict] = None,
                 **kw):
        import uuid
        from urllib.parse import urlencode
        if not token:
            raise ValueError(
                "GatewayTransport needs an SSO access token (the gateway "
                "authenticates it at the WS upgrade). Set AGENTMARK_GATEWAY_TOKEN "
                "in .env or pass token=…")
        self.request_type = request_type
        self._session_id = session_id or str(uuid.uuid4())
        self._opus_warned = False
        q = dict(self.DEFAULT_PARAMS)
        q.update(params or {})
        q["client_id"] = client_id
        q["token"] = token
        q["requestType"] = request_type
        url += ("&" if "?" in url else "?") + urlencode(q)
        # The upstream host session_id is the gateway's transaction id, which it
        # takes from this header (else it generates one). Pin it so a test can
        # correlate its session across gateway + host + dashboards.
        hdrs = {"x-transaction-id": self._session_id}
        hdrs.update(headers or {})
        super().__init__(url, headers=hdrs, **kw)
        self._out_rate = None
        self._opus_decoders = {}       # rate -> opuslib.Decoder (stateful, in order)

    # No CLIENT_AUDIO_READY on the gateway path — the host arms itself on
    # gemini_ready (announced by setupComplete). after_ready stays a no-op.

    def audio_message(self, chunk: bytes, sample_rate: int) -> dict:
        # data MUST be a numeric array (the gateway does `new Uint8Array(data)`).
        return {"data": list(chunk),
                "mimeType": f"audio/pcm;rate={sample_rate}",
                "requestType": self.request_type}

    def image_message(self, jpeg: bytes, image_path: Optional[str] = None) -> dict:
        # requestType 9 (whatsThis) routes the frame into the image_understanding
        # path; the gateway uploads it and forwards it to the host's pending vision
        # tool call. `data` is a numeric array, `mimeType` camelCase.
        return {"data": list(jpeg), "mimeType": "image/jpeg",
                "requestType": 9, "imagePath": image_path or "agentmark_frame.jpg"}

    def _decode_opus(self, data, rate: int) -> bytes:
        """Decode one Opus packet (a JSON byte-array, or base64 str) to PCM16.

        The gateway sends one message per Opus frame, so we feed them in arrival
        order to a persistent per-rate decoder (Opus is stateful across packets).
        Needs ``opuslib`` + the system ``libopus``; if that's unavailable we warn
        once and return ``b""`` — audio chunk *timing* metrics still work, but the
        transcript can't be recovered (no PCM to STT). Run the gateway with
        ``CONVERT_PCM_TO_OPUS_FOR_CLIENT=false`` to avoid Opus entirely."""
        frame = base64.b64decode(data) if isinstance(data, str) \
            else bytes(bytearray(data))
        dec = self._opus_decoders.get(rate)
        if dec is None:
            try:
                import opuslib
                dec = opuslib.Decoder(rate, 1)          # mono
            except Exception:      # opuslib missing OR libopus not loadable
                if not self._opus_warned:
                    import warnings
                    warnings.warn(
                        "gateway is sending Opus audio but it can't be decoded — "
                        "install Opus support (pip install "
                        "'agentmark-agent-testing[voice]', which pulls opuslib; "
                        "the system libopus must be present). Surfacing chunks for "
                        "timing only; transcript/STT checks won't work.")
                    self._opus_warned = True
                return b""
            self._opus_decoders[rate] = dec
        try:
            # frame_size = max samples/channel a packet can hold (Opus max 120ms).
            return dec.decode(frame, int(rate * 0.12))
        except Exception:
            return b""             # a single bad frame must not kill the turn

    def to_event(self, msg: dict) -> AgentEvent:
        # Everything the gateway sends the client is wrapped in `result`.
        r = msg.get("result") if isinstance(msg.get("result"), dict) else msg

        if r.get("setupComplete") is True or \
                str(r.get("setupComplete", "")).lower() == "true":
            return AgentEvent(EventKind.READY, raw=msg)

        # Agent speech. In PCM mode `data` is a base64 string; in Opus mode it's a
        # per-frame number array we cannot decode without libopus.
        data = r.get("data")
        mime = str(r.get("mimeType", ""))
        if data and "audio" in mime:
            rate = _rate_of(mime) or self._out_rate
            if "opus" in mime:
                pcm = self._decode_opus(data, rate or 24000)
            else:
                pcm = base64.b64decode(data) if isinstance(data, str) \
                    else bytes(bytearray(data))
            if rate:
                self._out_rate = rate
            return AgentEvent(EventKind.AUDIO, raw=msg, audio_bytes=len(pcm),
                              audio_pcm=pcm, sample_rate=rate)

        # Tool / function call. The gateway forwards the host's `function_response`
        # as `toolResponse`. Pull a callable name out of it (live tools encode the
        # name in `message`, e.g. "send_single_frame()"; some carry `name`; the
        # newer ToolResult shape may only carry `request_type`).
        tr = r.get("toolResponse")
        if isinstance(tr, dict):
            name = tr.get("name")
            if not name and isinstance(tr.get("message"), str):
                m = re.match(r"\s*([A-Za-z_]\w*)\s*\(", tr["message"])
                if m:
                    name = m.group(1)
            if not name and tr.get("request_type") is not None:
                name = f"request_type_{tr['request_type']}"
            if name:
                args = tr["arguments"] if isinstance(tr.get("arguments"), dict) \
                    else {k: v for k, v in tr.items() if k != "name"}
                return AgentEvent(EventKind.TOOL_CALL, raw=msg,
                                  tool=ToolCall(name=name, arguments=args))

        if r.get("interrupted") is True:
            return AgentEvent(EventKind.INTERRUPT, raw=msg)
        if r.get("turnComplete") is True or r.get("turn_complete") is True:
            return AgentEvent(EventKind.TURN_COMPLETE, raw=msg)
        return AgentEvent(EventKind.OTHER, raw=msg)


class GenericWebSocketTransport(WebSocketJSONTransport):
    """Adapt any JSON-over-WebSocket agent without subclassing: supply an
    ``audio_builder(chunk_b64, sample_rate) -> dict`` and an
    ``event_parser(msg) -> AgentEvent``."""

    def __init__(self, url: str, *,
                 audio_builder: Callable[[str, int], dict],
                 event_parser: Callable[[dict], AgentEvent],
                 has_ready_gate: bool = True, **kw):
        super().__init__(url, **kw)
        self._audio_builder = audio_builder
        self._event_parser = event_parser
        self.has_ready_gate = has_ready_gate

    def audio_message(self, chunk: bytes, sample_rate: int) -> dict:
        return self._audio_builder(base64.b64encode(chunk).decode(), sample_rate)

    def to_event(self, msg: dict) -> AgentEvent:
        return self._event_parser(msg)


def _loads(raw) -> dict:
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "ignore")
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return raw if isinstance(raw, dict) else {}


def _rate_of(mime_type: str) -> Optional[int]:
    if "rate=" in mime_type:
        try:
            return int(mime_type.split("rate=")[1].split(";")[0])
        except (ValueError, IndexError):
            return None
    return None
