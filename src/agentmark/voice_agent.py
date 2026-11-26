"""VoiceAgentAdapter — Agentmark's reality-loop client.

Protocol-agnostic: it drives a ``VoiceTransport`` (which speaks some agent's wire
protocol) and consumes only **normalized events**, so the same adapter, trace,
metrics, and assertions work against any voice stack. Give it a transport (or a
URL, which defaults to the voice ``/live_stream`` transport).

It streams caller audio, waits out an optional ready gate, and turns the agent's
event stream into the SAME ``ConversationTrace`` the text loop produces — plus
voice metrics: response latency, time-to-first-audio, dead-air, barge-in.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional, Union

import os

from .assertions import Expect
from .audio import AudioBuffer, merge_conversation
from .runner import RunResult, ScenarioReport
from .trace import ConversationTrace, Role, Turn
from .voice_transport import AgentEvent, EventKind, VoiceTransport


# Wire signals (function_response `message`) by which the voice agent asks its
# client for a camera frame. When we see one of these tool events mid-turn and a
# frame is configured, we send the JPEG back — exactly as the device client
# would — so the agent can "see" and describe it. `prewarm` is NOT here: it only
# arms the consent gate and does not request a frame.
FRAME_REQUEST_TOOLS = ("send_single_frame", "take_photo", "start_video")


def _merge_transcript(acc: str, piece: str) -> str:
    """Reconcile a streamed transcript update with the text so far.

    Handles the two ways agents stream a reply — without knowing which in advance:
      * CUMULATIVE partials ("Hi" → "Hi there" → "Hi there!")  → replace with the fuller text
      * INCREMENTAL deltas  ("Hi", " there", "!")                → append
    plus duplicate/echoed pieces. Result: the complete transcript either way.
    """
    if not piece:
        return acc
    if not acc:
        return piece
    if piece == acc or acc.endswith(piece):
        return acc                        # duplicate or repeated tail
    if piece.startswith(acc):
        return piece                      # cumulative growth → keep the fuller one
    return acc + piece                    # incremental delta → append


@dataclass
class VoiceMetrics:
    response_latency_ms: Optional[float] = None   # user audio end → first agent output
    time_to_first_audio_ms: Optional[float] = None
    max_dead_air_ms: Optional[float] = None       # largest gap between agent audio chunks
    agent_audio_ms: Optional[float] = None
    interrupted: bool = False


@dataclass
class VoiceTurnResult:
    transcript: str = ""
    tool_calls: list = field(default_factory=list)
    audio_bytes: int = 0
    audio_pcm: bytes = b""                              # agent speech PCM16 (capture)
    output_sample_rate: Optional[int] = None
    metrics: VoiceMetrics = field(default_factory=VoiceMetrics)
    raw_events: list = field(default_factory=list)
    image_sent: bytes = b""                             # camera frame we sent this turn
    frame_tool: Optional[str] = None                    # tool that requested the frame


class VoiceAgentAdapter:
    """Async client over a VoiceTransport. Use as an async context manager."""

    def __init__(self, transport: Union[VoiceTransport, str], *,
                 ready_timeout: float = 8.0, turn_timeout: float = 15.0):
        if isinstance(transport, str):
            from .voice_transport import LiveStreamTransport
            transport = LiveStreamTransport(transport)
        self.transport = transport
        self.ready_timeout = ready_timeout
        self.turn_timeout = turn_timeout

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def connect(self) -> None:
        await self.transport.connect()
        await self._wait_ready()

    async def close(self) -> None:
        await self.transport.close()

    async def _wait_ready(self) -> None:
        if not self.transport.has_ready_gate:
            return
        deadline = time.monotonic() + self.ready_timeout
        while time.monotonic() < deadline:
            ev = await self.transport.recv_event(timeout=self.ready_timeout)
            if ev is None:
                continue
            if ev.kind == EventKind.READY:
                await self.transport.after_ready()
                return
            if ev.kind == EventKind.CLOSED:
                raise ConnectionError("voice agent closed before signalling ready")
        raise TimeoutError("voice agent never signalled ready")

    async def say(self, audio: AudioBuffer,
                  speech_end_s: Optional[float] = None,
                  image: Optional[bytes] = None,
                  image_path: Optional[str] = None) -> VoiceTurnResult:
        """Stream one caller utterance and collect the agent's turn.

        Sending and receiving run CONCURRENTLY so the agent's first token is
        timestamped when it actually arrives — a real agent (Gemini Live) starts
        replying *during* the trailing silence we stream, so the old
        send-then-receive order measured ~0 ms latency.

        ``speech_end_s`` is the offset (seconds from the start of ``audio``) where
        the caller's real speech ends — i.e. before any trailing silence. Latency
        is anchored there, so it means "how long after the caller stopped talking
        did the agent start replying." Defaults to the full buffer length when not
        given (callers that pad silence should pass it).

        ``image`` (JPEG bytes) is the camera frame to hand the agent if it asks
        for one this turn (a ``send_single_frame``/``take_photo`` tool event). We
        send it exactly when the agent requests it — mirroring the device client
        — so the agent can see and describe it. ``image_path`` is optional
        metadata the agent stores with the frame."""
        t0 = time.monotonic()
        dur = audio.duration_ms / 1000.0
        # The end-of-speech wall-clock only advances while audio is paced in real
        # time. With realtime pacing (a live agent) anchor at the speech offset;
        # without it (tests: the whole buffer is delivered instantly) anchor at t0.
        realtime = getattr(self.transport, "realtime", True)
        anchor = t0 + (speech_end_s if speech_end_s is not None else dur) \
            if realtime else t0

        async def _send():
            await self.transport.send_audio(audio.to_pcm16(), audio.sample_rate)
            await self.transport.end_user_turn()

        send_task = asyncio.ensure_future(_send())
        try:
            res = await self._collect_turn(anchor, image=image,
                                           image_path=image_path)
        finally:
            if not send_task.done():   # turn ended before the padding finished
                send_task.cancel()
            try:
                await send_task
            except (asyncio.CancelledError, Exception):
                pass
        return res

    async def _collect_turn(self, t_user_end: float,
                            image: Optional[bytes] = None,
                            image_path: Optional[str] = None) -> VoiceTurnResult:
        res = VoiceTurnResult()
        first_output = first_audio = last_audio = None
        max_gap = 0.0
        # `first_output` (any event, incl. tool signals) anchors latency, but a
        # turn must only END once REAL content (speech/audio) has arrived. The
        # voice agent emits a premature `turn_complete` right after a bare tool
        # signal (`prewarm` gate-arming, or `send_single_frame` frame request)
        # BEFORE it actually speaks — ending on that would drop the spoken
        # question / the image description and desync the conversation.
        real_content = False

        while True:
            ev = await self.transport.recv_event(timeout=self.turn_timeout)
            if ev is None:
                break
            now = time.monotonic()
            res.raw_events.append(ev)

            if ev.kind == EventKind.TRANSCRIPT:
                first_output = first_output or now
                # Providers differ: some stream CUMULATIVE partials (each message
                # holds the full text so far), some stream INCREMENTAL deltas, and
                # `isFinal` is unreliable across them. Reconcile every text update
                # so we keep the COMPLETE transcript — not just the first partial
                # (the old bug that truncated replies to "Hello, how").
                if ev.text:
                    res.transcript = _merge_transcript(res.transcript, ev.text)
                    real_content = True
            elif ev.kind == EventKind.TOOL_CALL:
                first_output = first_output or now
                if ev.tool:
                    res.tool_calls.append(ev.tool)
                    # The agent is asking for a camera frame. Send the configured
                    # JPEG right now (once), like the device client would; the
                    # agent then streams its description in the SAME turn, which we
                    # keep collecting below.
                    if (image and not res.image_sent
                            and ev.tool.name in FRAME_REQUEST_TOOLS):
                        try:
                            await self.transport.send_image(image, image_path)
                            res.image_sent = image
                            res.frame_tool = ev.tool.name
                        except Exception:
                            pass  # a closed/again socket must not crash the turn
            elif ev.kind == EventKind.AUDIO:
                first_output = first_output or now
                if first_audio is None:
                    first_audio = now
                else:
                    max_gap = max(max_gap, now - last_audio)
                last_audio = now
                res.audio_bytes += ev.audio_bytes
                res.audio_pcm += ev.audio_pcm
                real_content = True
                if ev.sample_rate:
                    res.output_sample_rate = ev.sample_rate
            elif ev.kind == EventKind.INTERRUPT:
                res.metrics.interrupted = True
            elif ev.kind == EventKind.TURN_COMPLETE:
                # Ignore a turn_complete that arrives before any real content —
                # the agent's silent post-setup turn, or the premature one it
                # emits right after a bare tool signal (prewarm / send_single_frame)
                # before it speaks. End only once speech/audio has actually come.
                if real_content:
                    break
            elif ev.kind == EventKind.CLOSED:
                break
            # METRIC / OTHER are ignored

        res.transcript = res.transcript.strip()
        m = res.metrics
        if first_output is not None:
            m.response_latency_ms = (first_output - t_user_end) * 1000.0
        if first_audio is not None:
            m.time_to_first_audio_ms = (first_audio - t_user_end) * 1000.0
            m.max_dead_air_ms = max_gap * 1000.0
        if res.output_sample_rate and res.audio_bytes:
            m.agent_audio_ms = res.audio_bytes / 2 / res.output_sample_rate * 1000.0
        return res


async def voice_converse(adapter: VoiceAgentAdapter, lines: list,
                         voice=None, tts=None, sample_rate: int = 16000,
                         scenario_id: str = "voice", lead_silence_s: float = 0.0,
                         trail_silence_s: float = 0.0, noise=None,
                         audio_dir: Optional[str] = None,
                         image=None, stt=None,
                         stt_language: str = "en-IN") -> ConversationTrace:
    """Render each line to speech, stream it, and build the shared trace (with
    voice metrics on each agent turn). Optional lead/trail silence gives a real
    agent's VAD a clean speech→silence turn to detect. ``noise`` (a NoiseConfig)
    injects realism — accents come from ``voice``, background/telephony from here.

    ``image`` (a file path or JPEG ``bytes``) is the camera frame handed to the
    agent whenever it asks for one during the call (a ``send_single_frame`` /
    ``take_photo`` tool event) — this is how we exercise the vision path
    (DESCRIBE_SCENE, take a photo) and check the agent actually describes the frame.
    Non-JPEG files are normalized to JPEG (the agent accepts JPEG only).

    If ``audio_dir`` is set, the exact audio of every turn is written there as
    WAV: ``turn{i}_user.wav`` (what we sent) and ``turn{i}_agent.wav`` (what the
    agent spoke), plus three whole-conversation tracks — ``user.wav``,
    ``agent.wav`` (each silence-padded to full length) and ``mixed.wav`` (the two
    summed = the call recording), built by ``merge_conversation``. Any camera
    frame actually sent is written as ``turn{i}_frame.jpg`` and recorded on the
    trace (``trace.meta['frames']``) so the dashboard can show what the agent
    was shown."""
    import numpy as np
    from .tts import render

    if audio_dir:
        os.makedirs(audio_dir, exist_ok=True)
    segments = []          # (speaker, AudioBuffer) in conversation order → mixed

    frame_bytes = None
    if image is not None:
        if isinstance(image, (bytes, bytearray)):
            frame_bytes = bytes(image)
        else:
            from .vision import load_frame
            frame_bytes = load_frame(image)
    frames = []            # camera frames actually sent, for the trace/dashboard

    trace = ConversationTrace(scenario_id=scenario_id)
    for i, line in enumerate(lines):
        audio = render(line, voice=voice, sample_rate=sample_rate, tts=tts,
                       noise=noise)
        speech_end_s = lead_silence_s + audio.duration_ms / 1000.0  # before padding
        if lead_silence_s or trail_silence_s:
            lead = np.zeros(int(sample_rate * lead_silence_s), dtype=np.float32)
            trail = np.zeros(int(sample_rate * trail_silence_s), dtype=np.float32)
            audio = AudioBuffer(np.concatenate([lead, audio.samples, trail]), sample_rate)
        trace.add(Turn(Role.USER, content=line,
                       audio={"duration_ms": audio.duration_ms,
                              "sample_rate": sample_rate}))
        frame_path = f"agentmark_frame_turn{i}.jpg" if frame_bytes else None
        result = await adapter.say(audio, speech_end_s=speech_end_s,
                                   image=frame_bytes, image_path=frame_path)
        # Recover the transcript by STT when the wire didn't carry one (the gateway
        # forwards only audio to the client). Only transcribe when we actually
        # have agent speech and no text already — so direct-path transcripts are
        # never overwritten and silent turns cost nothing.
        stt_used = False
        if stt is not None and result.audio_pcm and not result.transcript.strip():
            try:
                text = stt.transcribe(result.audio_pcm,
                                      result.output_sample_rate or sample_rate,
                                      stt_language)
                if text:
                    result.transcript = text
                    stt_used = True
            except Exception:
                pass  # STT is best-effort; a failure must not crash the run
        agent_meta = {"voice_metrics": asdict(result.metrics)}
        if stt_used:
            agent_meta["transcript_source"] = "stt"
        if result.image_sent:
            rec = {"turn": i, "tool": result.frame_tool,
                   "bytes": len(result.image_sent),
                   "described": bool(result.transcript)}
            if audio_dir:
                fp = os.path.abspath(os.path.join(audio_dir, f"turn{i}_frame.jpg"))
                with open(fp, "wb") as fh:
                    fh.write(result.image_sent)
                rec["path"] = fp
            frames.append(rec)
            agent_meta["frame"] = rec
        trace.add(Turn(Role.AGENT, content=result.transcript,
                       tool_calls=list(result.tool_calls),
                       latency_ms=result.metrics.response_latency_ms,
                       audio={"agent_audio_ms": result.metrics.agent_audio_ms,
                              "sample_rate": result.output_sample_rate},
                       meta=agent_meta))
        if audio_dir:
            agent_rate = result.output_sample_rate or sample_rate
            agent_audio = AudioBuffer.from_pcm16(result.audio_pcm, agent_rate)
            audio.save_wav(os.path.join(audio_dir, f"turn{i}_user.wav"))
            agent_audio.save_wav(os.path.join(audio_dir, f"turn{i}_agent.wav"))
            segments.append(("user", audio))
            segments.append(("agent", agent_audio))

    if audio_dir and segments:
        user_track, agent_track, mixed = merge_conversation(
            segments, target_rate=sample_rate)
        user_track.save_wav(os.path.join(audio_dir, "user.wav"))
        agent_track.save_wav(os.path.join(audio_dir, "agent.wav"))
        mixed_path = os.path.join(audio_dir, "mixed.wav")
        mixed.save_wav(mixed_path)
        # Record the recording's location on the trace so the dashboard can link
        # the mixed call audio in /history (meta round-trips through the store).
        trace.meta["audio_dir"] = audio_dir
        trace.meta["mixed_audio"] = os.path.abspath(mixed_path)
    if frames:
        trace.meta["frames"] = frames
    return trace


@dataclass
class VoiceScenario:
    """A reality-loop scenario. Async counterpart of ``Scenario``.

    ``transport_factory`` builds a FRESH transport per run (new connection +
    session), so N runs are independent — essential for a real pass-rate."""
    id: str
    transport_factory: Callable[[], VoiceTransport]
    lines: list                                        # caller utterances
    voice: object = None                               # VoiceProfile
    tts: object = None
    noise: object = None                               # NoiseConfig (realism)
    sample_rate: int = 16000
    checks: Optional[Callable[[Expect], None]] = None
    judge: object = None
    rubric: str = ""
    runs: int = 1                                      # stochasticity → pass-rate
    description: str = ""
    lead_silence_s: float = 0.3
    trail_silence_s: float = 2.0
    ready_timeout: float = 15.0
    turn_timeout: float = 35.0
    audio_dir: Optional[str] = None                    # capture WAVs here if set
    image: object = None                               # camera frame (path/bytes)
                                                       # sent when the agent asks
    stt: object = None                                 # STT to recover the agent
                                                       # transcript from audio when
                                                       # the transport carries none
                                                       # (gateway path)
    stt_language: str = "en-IN"


def _scenario_slug(scenario_id: str) -> str:
    """Filesystem-safe scenario id (``voice/photo…[hi]`` → ``voice_photo…[hi]``)."""
    return scenario_id.replace("/", "_").replace(os.sep, "_")


async def run_voice_scenario(scenario: VoiceScenario, run_index: int = 0) -> RunResult:
    adapter = VoiceAgentAdapter(scenario.transport_factory(),
                                ready_timeout=scenario.ready_timeout,
                                turn_timeout=scenario.turn_timeout)
    run_audio_dir = None
    if scenario.audio_dir:
        run_audio_dir = os.path.join(scenario.audio_dir,
                                     _scenario_slug(scenario.id), f"run{run_index}")
    try:
        async with adapter:
            trace = await voice_converse(
                adapter, scenario.lines, voice=scenario.voice, tts=scenario.tts,
                sample_rate=scenario.sample_rate, scenario_id=scenario.id,
                lead_silence_s=scenario.lead_silence_s,
                trail_silence_s=scenario.trail_silence_s, noise=scenario.noise,
                audio_dir=run_audio_dir, image=scenario.image,
                stt=scenario.stt, stt_language=scenario.stt_language)
    except Exception as e:  # a failed connection/turn is a failed run, not a crash
        return RunResult(scenario.id, ConversationTrace(scenario_id=scenario.id),
                         passed=False, error=repr(e))

    e = Expect(trace)
    if scenario.checks:
        scenario.checks(e)
    judge_result = None
    if scenario.judge and scenario.rubric:
        judge_result = scenario.judge.evaluate(trace, scenario.rubric)
    passed = e.ok and (judge_result.passed if judge_result else True)
    return RunResult(scenario.id, trace, assertions=e.results,
                     judge=judge_result, passed=passed)


async def evaluate_voice(scenario: VoiceScenario) -> ScenarioReport:
    """Run the voice scenario ``runs`` times → a ScenarioReport with pass-rate.
    (Sequential — each run needs its own live connection.)"""
    runs = [await run_voice_scenario(scenario, i) for i in range(max(1, scenario.runs))]
    return ScenarioReport(scenario.id, runs, description=scenario.description)
