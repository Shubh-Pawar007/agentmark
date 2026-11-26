#!/usr/bin/env python3
"""Prove the LIVE-AI video path end-to-end through the voice gateway.

This is a *proof script* (not part of the SDK yet). It drives the "start live ai"
flow the way a real device client does, then streams a set of QA-supplied JPEG
frames as **realtime video at ~2 FPS** and captures the agent's spoken response.

Why this is different from the single-frame DESCRIBE_SCENE / whats-this path
--------------------------------------------------------------------------
* DESCRIBE_SCENE / take_photo  → ONE frame, delivered as a photo request
  (gateway ``requestType:9``) that the host binds to a pending tool call.
* start_live_ai             → the agent emits ``open_camera()`` (request_type 2),
  sets ``session_state.live_ai_active = True``, and the client then STREAMS many
  JPEG frames as realtime video. On the gateway that frame is ``requestType:1`` with
  ``mimeType:"image/jpeg"`` — the SAME requestType as audio, NOT 9. The gateway
  re-frames each into the host ``{"blob":{"mime_type":"image/jpeg",...}}`` which
  the host feeds to Gemini via ``send_realtime_input`` (raw realtime video).

Wire contract exercised here (client -> gateway :8500):
    connect ?client_id=&token=<SSO JWT>&voice_character=m&requestType=1
    ready gate: {"result":{"setupComplete":true}}
    audio  frame: {"data":[..pcm bytes..], "mimeType":"audio/pcm;rate=16000", "requestType":1}
    VIDEO  frame: {"data":[..jpeg bytes..],"mimeType":"image/jpeg",        "requestType":1}
    outbound: {"result":{"data":<b64 audio>,"mimeType":"audio/..","toolResponse":{..},..}}
              (gateway DROPS the transcript -> we STT the returned audio)

Run the gateway with CONVERT_PCM_TO_OPUS_FOR_CLIENT=false so audio-out is PCM
(otherwise you need opuslib+libopus for the STT step).

Usage
-----
    python scripts/live_ai_video.py IMAGES... [options]

    IMAGES can be image files and/or a directory (all images in it, sorted).
    Any format (png/jpg/webp/...) — each is normalized to JPEG.

    python scripts/live_ai_video.py ./qa_frames --token "$SSO_JWT" --fps 2 \
        --loop-seconds 8 -o ./out

Options:
    --fps N            frames per second (default 2 — the real client cadence)
    --loop-seconds N   keep streaming, looping the image set, for N seconds
                       (default: one pass through the images)
    --tail-seconds N   keep listening N s after the last frame for the reply (6)
    --gateway-url URL    default: AGENTMARK_GATEWAY_URL or ws://localhost:8500/
    --token JWT        SSO access token (default: AGENTMARK_GATEWAY_TOKEN / .env)
    --client-id ID     default: AGENTMARK_CLIENT_ID
    --voice m|f        default: AGENTMARK_VOICE_CHARACTER
    --stt-language     default: AGENTMARK_STT_LANGUAGE (en-IN)
    --force            stream frames even if open_camera() was never seen
    -o, --out DIR      where to save agent_live.wav + transcript.txt
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

# Run main's SDK from this worktree without reinstalling.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agentmark.audio import AudioBuffer                         # noqa: E402
from agentmark.config import get_settings                       # noqa: E402
from agentmark.stt import default_stt                           # noqa: E402
from agentmark.tts import render, ScriptedTTS                   # noqa: E402
from agentmark.vision import load_frame                         # noqa: E402
from agentmark.voice_transport import (                         # noqa: E402
    GatewayTransport, EventKind,
)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
INPUT_RATE = 16000                 # caller audio rate (host expects 16k PCM16)
# The agent's client-facing signal for start_live_ai is `open_camera()`
# (request_type 2). start_video/start_realtime are near-synonyms; watch them all.
LIVE_AI_SIGNALS = ("open_camera", "start_live_ai", "start_video", "start_realtime")
STOP_SIGNALS = ("bye_mitr", "stop_live_ai", "close_camera")


class LiveAIGatewayTransport(GatewayTransport):
    """Gateway transport + the one missing primitive: a live-AI VIDEO frame.

    ``send_image`` (inherited) is the single-photo path (requestType 9). Live AI
    needs requestType 1 (image/jpeg) — the same channel as audio — so the gateway
    re-frames it as realtime video into the host instead of a photo tool-call."""

    async def send_video_frame(self, jpeg: bytes, image_path: str | None = None) -> None:
        if self._ws is None:
            return
        msg = {
            "data": list(jpeg),                 # numeric array: gateway does new Uint8Array(data)
            "mimeType": "image/jpeg",
            "requestType": self.request_type,   # 1 = host/live (NOT 9 = whatsThis photo)
            "imagePath": image_path or "agentmark_live_frame.jpg",
        }
        await self._ws.send(json.dumps(msg))


def collect_images(paths: list[str]) -> list[tuple[str, bytes]]:
    """Expand files/dirs -> ordered [(path, jpeg_bytes)]. QA-supplied images."""
    files: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(
                os.path.join(p, f) for f in os.listdir(p)
                if os.path.splitext(f)[1].lower() in IMG_EXTS
            )
        elif os.path.isfile(p):
            files.append(p)
        else:
            raise SystemExit(f"not found: {p}")
    if not files:
        raise SystemExit("no images found in the given paths")
    return [(f, load_frame(f)) for f in files]   # normalize each to JPEG


def resolve_token(cli_token: str | None, settings) -> str:
    token = cli_token or settings.gateway_token or os.environ.get("AGENTMARK_GATEWAY_TOKEN")
    if not token:
        # convenience: pull it from the sibling release repo's .env if present
        env = os.path.expanduser("~/agentmark/.env")
        if os.path.isfile(env):
            for line in open(env):
                if line.strip().startswith("AGENTMARK_GATEWAY_TOKEN="):
                    token = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not token:
        raise SystemExit("no SSO token — pass --token or set AGENTMARK_GATEWAY_TOKEN")
    return token


class Session:
    """Shared state a background receiver feeds while the driver orchestrates."""

    def __init__(self):
        self.ready = asyncio.Event()
        self.live_ai = asyncio.Event()     # open_camera() / start_live_ai seen
        self.stopped = asyncio.Event()     # bye_mitr / stop
        self.pcm = bytearray()             # accumulated agent audio (whole session)
        self.out_rate: int | None = None
        self.tools: list[str] = []
        self._run = True

    async def receive(self, transport):
        while self._run:
            ev = await transport.recv_event(timeout=0.5)
            if ev is None:
                continue
            if ev.kind is EventKind.CLOSED:
                break
            if ev.kind is EventKind.READY:
                self.ready.set()
            elif ev.kind is EventKind.AUDIO:
                if ev.audio_pcm:
                    self.pcm += ev.audio_pcm
                if ev.sample_rate:
                    self.out_rate = ev.sample_rate
            elif ev.kind is EventKind.TOOL_CALL and ev.tool:
                name = ev.tool.name
                self.tools.append(name)
                print(f"    · tool: {name}({_short(ev.tool.arguments)})")
                if any(s in name for s in LIVE_AI_SIGNALS):
                    self.live_ai.set()
                if any(s in name for s in STOP_SIGNALS):
                    self.stopped.set()

    def stop(self):
        self._run = False


def _short(d) -> str:
    try:
        s = json.dumps(d, ensure_ascii=False)
    except Exception:
        s = str(d)
    return s if len(s) <= 80 else s[:77] + "..."


async def say(transport, text: str, *, tts=None, trail_silence_s: float = 1.6):
    """TTS `text` -> PCM16 @16k -> stream to the agent, then trailing silence so
    the agent's server-side VAD detects end-of-turn."""
    print(f"  caller: {text!r}")
    pcm = render(text, sample_rate=INPUT_RATE, tts=tts).to_pcm16()
    await transport.send_audio(pcm, INPUT_RATE)
    if trail_silence_s:
        silence = b"\x00\x00" * int(INPUT_RATE * trail_silence_s)
        await transport.send_audio(silence, INPUT_RATE)


async def wait_for(event: asyncio.Event, seconds: float) -> bool:
    try:
        await asyncio.wait_for(event.wait(), timeout=seconds)
        return True
    except asyncio.TimeoutError:
        return False


async def run(args) -> int:
    settings = get_settings()
    token = resolve_token(args.token, settings)
    gateway_url = args.gateway_url or settings.gateway_url
    images = collect_images(args.images)
    tts = ScriptedTTS() if args.scripted_tts else None    # offline tone TTS for mock runs
    print(f"loaded {len(images)} frame(s); streaming @ {args.fps} fps "
          f"through {gateway_url}" + ("  [scripted TTS]" if tts else ""))

    transport = LiveAIGatewayTransport(
        gateway_url, token=token,
        client_id=args.client_id or settings.client_id,
        params={"voice_character": args.voice or settings.voice_character},
        realtime=True,
    )
    sess = Session()

    try:
        await transport.connect()
    except (ConnectionRefusedError, OSError) as e:
        print(f"!! could not connect to the gateway at {gateway_url}: {e}\n"
              f"   Is the gateway_server running on that port? Start it with\n"
              f"   CONVERT_PCM_TO_OPUS_FOR_CLIENT=false and pointed at a live host,\n"
              f"   or use --gateway-url to target a running gateway.")
        return 2
    receiver = asyncio.create_task(sess.receive(transport))
    try:
        if not await wait_for(sess.ready, 20):
            print("!! never got setupComplete (ready gate). Is the gateway up + token valid?")
            return 2
        print("  ready (setupComplete)")
        await transport.after_ready()

        # ---- drive the confirm-then-act start_live_ai flow ------------------
        await say(transport, "Start live A I.", tts=tts)
        if not await wait_for(sess.live_ai, 12):
            await say(transport, "Yes, please turn on live A I and tell me what you see.",
                      tts=tts)
            await wait_for(sess.live_ai, 12)

        if sess.live_ai.is_set():
            print("  >> live AI armed (open_camera). Streaming video frames...")
        elif args.force:
            print("  !! open_camera() not seen — streaming anyway (--force)")
        else:
            print("  !! agent never armed live AI (no open_camera). Tools seen:",
                  sess.tools or "none")
            print("     Re-run with --force to stream regardless, or check the agent/phrasing.")
            return 3

        # ---- stream the QA frames as realtime video @ fps -------------------
        interval = 1.0 / max(0.1, args.fps)
        start = time.monotonic()
        sent = 0
        i = 0
        while True:
            path, jpeg = images[i % len(images)]
            await transport.send_video_frame(jpeg, image_path=os.path.basename(path))
            sent += 1
            print(f"    frame {sent:>3}: {os.path.basename(path)} ({len(jpeg)} B)")
            i += 1
            done_pass = i >= len(images)
            elapsed = time.monotonic() - start
            if args.loop_seconds:
                if elapsed >= args.loop_seconds:
                    break
            elif done_pass:
                break
            if sess.stopped.is_set():
                print("    agent ended the session (bye_mitr); stopping stream.")
                break
            await asyncio.sleep(interval)

        print(f"  streamed {sent} frame(s) in {time.monotonic()-start:.1f}s; "
              f"listening {args.tail_seconds}s for the reply...")
        # optionally nudge the agent to wrap up so it speaks its description
        if args.stop_utterance:
            await say(transport, args.stop_utterance, tts=tts)
        await asyncio.sleep(args.tail_seconds)
    finally:
        sess.stop()
        await transport.close()
        await receiver

    # ---- results ------------------------------------------------------------
    rate = sess.out_rate or 24000
    print(f"\n=== RESULT ===  agent audio: {len(sess.pcm)} B PCM @ {rate} Hz "
          f"(~{len(sess.pcm)/2/rate:.1f}s) | tools: {sess.tools or 'none'}")
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    transcript = ""
    if sess.pcm:
        if args.out:
            wav = AudioBuffer.from_pcm16(bytes(sess.pcm), rate).to_wav_bytes()
            wav_path = os.path.join(args.out, "agent_live.wav")
            with open(wav_path, "wb") as f:
                f.write(wav)
            print("  saved", wav_path)
        if args.no_stt:
            print("  (STT skipped: --no-stt)")
        else:
            try:
                stt = default_stt()
                transcript = stt.transcribe(bytes(sess.pcm), rate,
                                            language_code=args.stt_language
                                            or settings.stt_language)
            except Exception as e:
                print("  STT failed:", e)
    print(f"\n  agent said (STT): {transcript!r}")
    if args.out and transcript:
        with open(os.path.join(args.out, "transcript.txt"), "w") as f:
            f.write(transcript + "\n")

    saw_live = any(s in t for t in sess.tools for s in LIVE_AI_SIGNALS)
    ok = saw_live and bool(transcript.strip())
    print(f"\n  {'PASS' if ok else 'CHECK'}: "
          f"live-AI armed={saw_live}, got spoken reply={bool(transcript.strip())}")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="image files and/or a directory")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--loop-seconds", type=float, default=0.0)
    ap.add_argument("--tail-seconds", type=float, default=6.0)
    ap.add_argument("--gateway-url", default=None)
    ap.add_argument("--token", default=None)
    ap.add_argument("--client-id", default=None)
    ap.add_argument("--voice", default=None, choices=["m", "f"])
    ap.add_argument("--stt-language", default=None)
    ap.add_argument("--stop-utterance", default="Okay, stop live A I now.",
                    help="utterance sent after streaming to prompt the agent to "
                         "speak its description / end (set '' to skip)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--scripted-tts", action="store_true",
                    help="use offline tone TTS for caller audio (no Google creds; "
                         "for mock/offline runs — the real agent needs real speech)")
    ap.add_argument("--no-stt", action="store_true",
                    help="skip transcribing the agent's audio (still saves the wav)")
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args(argv)
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
