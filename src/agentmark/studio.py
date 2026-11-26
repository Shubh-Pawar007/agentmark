"""Voice Studio — the browser interface where you/QA author test audio.

Type a line, pick a voice (persona), set the base sample rate, dial in noise,
then Preview (plays in-browser) or download the raw ``.pcm`` that gets streamed
to the voice agent. It's a self-contained FastAPI app serving one HTML page —
no Node build, no external assets.

    agentmark voice serve            # then open http://127.0.0.1:8770

The TTS backend is injectable so tests can run it fully offline.
"""

from __future__ import annotations

import os
from typing import Optional

from pydantic import BaseModel

from .audio import NoiseConfig, apply_noise, resample
from .tts import TTS, VoiceProfile, default_tts, render


class RenderReq(BaseModel):
    text: str
    language_code: str = "en-IN"
    voice: str = "en-IN-Neural2-A"
    gender: str = "FEMALE"
    speaking_rate: float = 1.0
    pitch: float = 0.0
    sample_rate: int = 16000
    noise_kind: str = "none"
    snr_db: float = 20.0


class SendReq(RenderReq):
    """A render request plus where to stream it (the live /live_stream agent)."""
    agent_url: str = "ws://localhost:2005/live_stream"
    user_id: str = "agentmark_tester"
    ready_timeout: float = 15.0
    turn_timeout: float = 35.0
    lead_silence_s: float = 0.3
    trail_silence_s: float = 2.0
    debug: bool = False               # include the raw agent event stream
    # A live agent's server-side VAD tends to miss very short utterances (a bare
    # "yes" is ~0.7s of clean TTS — below the ~1s it reliably commits). Stretch
    # sub-threshold speech by slowing the rate so the words are unchanged but the
    # turn is long enough to detect. 0 disables. See _render_for_agent.
    min_speech_s: float = 1.2


class SessionStartReq(BaseModel):
    """Open a persistent multi-turn conversation with a live /live_stream agent."""
    agent_url: str = "ws://localhost:2005/live_stream"
    user_id: str = "agentmark_tester"
    ready_timeout: float = 15.0
    turn_timeout: float = 35.0
    lead_silence_s: float = 0.3
    trail_silence_s: float = 2.0


class SessionSayReq(RenderReq):
    """Send one more caller turn into an already-open session."""
    session_id: str
    debug: bool = False
    min_speech_s: float = 1.2         # stretch sub-threshold speech (see SendReq)


class SessionEndReq(BaseModel):
    session_id: str


async def stream_to_agent(audio, *, url: Optional[str] = None, transport=None,
                          user_id: str = "agentmark_tester",
                          ready_timeout: float = 15.0, turn_timeout: float = 35.0,
                          lead_silence_s: float = 0.3,
                          trail_silence_s: float = 2.0, debug: bool = False) -> dict:
    """Stream one rendered utterance to a live voice agent and return what it did.

    Reuses the reality-loop client, so the browser 'Send to agent' path is the
    same code the CLI/scenarios use. ``transport`` is injectable for offline tests
    (point it at the voice mock)."""
    import numpy as np

    from .audio import AudioBuffer
    from .voice_agent import VoiceAgentAdapter
    from .voice_transport import EventKind, LiveStreamTransport

    if transport is None:
        if not url:
            raise ValueError("url or transport is required")
        transport = LiveStreamTransport(url, user_id=user_id, realtime=True)

    sr = audio.sample_rate
    speech_end_s = lead_silence_s + audio.duration_ms / 1000.0  # before padding
    if lead_silence_s or trail_silence_s:  # give the agent's VAD a clean turn
        lead = np.zeros(int(sr * lead_silence_s), dtype=np.float32)
        trail = np.zeros(int(sr * trail_silence_s), dtype=np.float32)
        audio = AudioBuffer(np.concatenate([lead, audio.samples, trail]), sr)

    async with VoiceAgentAdapter(transport, ready_timeout=ready_timeout,
                                 turn_timeout=turn_timeout) as adapter:
        r = await adapter.say(audio, speech_end_s=speech_end_s)

    return _turn_dict(r, debug)


def _turn_dict(r, debug: bool = False) -> dict:
    """Serialize one VoiceTurnResult to the JSON shape the Studio UI renders.

    Shared by the single-shot ``/api/send-to-agent`` path and the multi-turn
    ``/api/session/say`` path so both show identical transcript/tools/metrics."""
    from .voice_transport import EventKind

    m = r.metrics
    out = {
        "transcript": r.transcript,
        "tool_calls": [{"name": t.name, "arguments": t.arguments}
                       for t in r.tool_calls],
        "metrics": {
            "response_latency_ms": m.response_latency_ms,
            "time_to_first_audio_ms": m.time_to_first_audio_ms,
            "max_dead_air_ms": m.max_dead_air_ms,
            "agent_audio_ms": m.agent_audio_ms,
            "interrupted": m.interrupted,
        },
        "audio_bytes": r.audio_bytes,
        "output_sample_rate": r.output_sample_rate,
    }
    if not r.transcript and not r.tool_calls and not r.audio_bytes:
        # The agent produced nothing this turn — almost always its server-side
        # VAD didn't detect the caller's speech. Say so instead of a silent blank.
        out["note"] = ("no response — the agent's VAD likely missed this "
                       "utterance; try a fuller phrase or a lower speaking rate")
    if debug:  # the raw agent event stream — see exactly what /live_stream sent
        out["events"] = [
            {"kind": ev.kind.value, "text": ev.text, "is_final": ev.is_final,
             "tool": ev.tool.name if ev.tool else None,
             "audio_bytes": ev.audio_bytes}
            for ev in r.raw_events
            if ev.text or ev.tool or ev.kind in (EventKind.TURN_COMPLETE,
                                                 EventKind.INTERRUPT, EventKind.CLOSED)
        ]
    return out


class _Session:
    """A live, persistent /live_stream conversation held open across HTTP requests.

    HTTP is stateless but a voice conversation is not — the agent keeps context
    on its side of one websocket. So the ``VoiceAgentAdapter`` (and its socket)
    is opened once at ``/api/session/start`` and reused for every ``say`` until
    ``/api/session/end`` or idle expiry. One adapter across many turns is the
    same pattern ``voice_chat.chat()`` uses; here it just outlives the request.
    """

    def __init__(self, adapter, lead_silence_s: float, trail_silence_s: float):
        import asyncio
        import time

        from .trace import ConversationTrace

        self.adapter = adapter
        self.lead = lead_silence_s
        self.trail = trail_silence_s
        self.lock = asyncio.Lock()          # serialize turns (guards the socket)
        self.turn_count = 0
        self.last_active = time.monotonic()
        self.trace = ConversationTrace(
            scenario_id="voice-studio",
            meta={"mode": "voice-studio-multiturn"})

    def touch(self) -> None:
        import time
        self.last_active = time.monotonic()

    def idle_s(self) -> float:
        import time
        return time.monotonic() - self.last_active

    def _pad(self, buf):
        """Lead/trail silence so the agent's VAD sees a clean speech→silence turn."""
        import numpy as np

        from .audio import AudioBuffer
        sr = buf.sample_rate
        speech_end_s = self.lead + buf.duration_ms / 1000.0
        if self.lead or self.trail:
            lead = np.zeros(int(sr * self.lead), dtype=np.float32)
            trail = np.zeros(int(sr * self.trail), dtype=np.float32)
            buf = AudioBuffer(np.concatenate([lead, buf.samples, trail]), sr)
        return buf, speech_end_s

    async def say(self, buf, text: str, debug: bool = False) -> dict:
        from dataclasses import asdict

        from .trace import Role, Turn

        padded, speech_end_s = self._pad(buf)
        self.trace.add(Turn(Role.USER, content=text,
                            audio={"duration_ms": padded.duration_ms,
                                   "sample_rate": buf.sample_rate}))
        r = await self.adapter.say(padded, speech_end_s=speech_end_s)
        m = r.metrics
        self.trace.add(Turn(Role.AGENT, content=r.transcript,
                            tool_calls=list(r.tool_calls),
                            latency_ms=m.response_latency_ms,
                            audio={"agent_audio_ms": m.agent_audio_ms,
                                   "sample_rate": r.output_sample_rate},
                            meta={"voice_metrics": asdict(m)}))
        self.turn_count += 1
        self.touch()
        out = _turn_dict(r, debug)
        out["turn"] = self.turn_count
        return out

    async def close(self) -> None:
        await self.adapter.close()


# Curated Indian-locale voices (personas). /api/voices tries a live lookup and
# falls back to this list.
CURATED_VOICES = [
    {"name": "en-IN-Neural2-A", "language_code": "en-IN", "gender": "FEMALE"},
    {"name": "en-IN-Neural2-B", "language_code": "en-IN", "gender": "MALE"},
    {"name": "en-IN-Neural2-C", "language_code": "en-IN", "gender": "MALE"},
    {"name": "en-IN-Neural2-D", "language_code": "en-IN", "gender": "FEMALE"},
    {"name": "hi-IN-Neural2-A", "language_code": "hi-IN", "gender": "FEMALE"},
    {"name": "hi-IN-Neural2-B", "language_code": "hi-IN", "gender": "MALE"},
    {"name": "hi-IN-Neural2-C", "language_code": "hi-IN", "gender": "MALE"},
    {"name": "hi-IN-Neural2-D", "language_code": "hi-IN", "gender": "FEMALE"},
    {"name": "mr-IN-Standard-A", "language_code": "mr-IN", "gender": "FEMALE"},
    {"name": "mr-IN-Standard-B", "language_code": "mr-IN", "gender": "MALE"},
    {"name": "mr-IN-Standard-C", "language_code": "mr-IN", "gender": "FEMALE"},
]


def create_app(tts: Optional[TTS] = None):
    from fastapi import FastAPI, HTTPException, Response
    from fastapi.responses import HTMLResponse, JSONResponse

    engine = tts or default_tts()
    app = FastAPI(title="Agentmark Voice Studio")

    def _render(req: RenderReq):
        if not req.text.strip():
            raise HTTPException(400, "text is required")
        voice = VoiceProfile(language_code=req.language_code, name=req.voice,
                             gender=req.gender, speaking_rate=req.speaking_rate,
                             pitch=req.pitch)
        noise = NoiseConfig(kind=req.noise_kind, snr_db=req.snr_db)
        try:
            return render(req.text, voice=voice, sample_rate=req.sample_rate,
                          noise=noise, tts=engine)
        except Exception as e:  # surface TTS/voice errors to the UI
            raise HTTPException(502, f"synthesis failed: {e}")

    def _render_for_agent(req):
        """Render, then stretch a too-short utterance so the agent's VAD catches
        it. Slowing the rate keeps the exact words; the buffer just gets longer.
        Returns (audio, note-or-None) — the note tells the UI what we did.

        TTS duration doesn't scale linearly with rate, so a single estimate
        under/overshoots. Iterate from the *measured* duration (with a little
        overshoot) until we clear the floor or bottom out at rate 0.5."""
        buf = _render(req)
        floor_ms = (getattr(req, "min_speech_s", 0.0) or 0.0) * 1000.0
        orig_ms = buf.duration_ms
        rate = req.speaking_rate
        for _ in range(3):  # cap TTS calls; usually converges in 1–2
            if not floor_ms or buf.duration_ms <= 0 or buf.duration_ms >= floor_ms:
                break
            new_rate = max(0.4, rate * buf.duration_ms / floor_ms * 0.9)  # overshoot
            if new_rate >= rate:                          # can't slow further
                break
            rate = new_rate
            buf = _render(req.model_copy(update={"speaking_rate": rate}))
        if buf.duration_ms > orig_ms:
            note = (f"short utterance stretched {orig_ms:.0f}→"
                    f"{buf.duration_ms:.0f}ms (rate {rate:.2f}) so the "
                    f"agent's VAD detects it")
            return buf, note
        return buf, None

    @app.get("/", response_class=HTMLResponse)
    def index():
        return _PAGE

    _ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
    _ICONS = {  # request name -> (file on disk, media type)
        "favicon.svg": ("agentmark.svg", "image/svg+xml"),
        "favicon.ico": ("favicon.ico", "image/x-icon"),
        "apple-touch-icon.png": ("apple-touch-icon.png", "image/png"),
        "apple-touch-icon-precomposed.png": ("apple-touch-icon.png", "image/png"),
        "favicon-32.png": ("favicon-32.png", "image/png"),
        "favicon-16.png": ("favicon-16.png", "image/png"),
    }

    @app.get("/{icon}")
    def icon(icon: str):
        from fastapi.responses import FileResponse
        if icon not in _ICONS:
            raise HTTPException(404, "not found")
        fname, media = _ICONS[icon]
        return FileResponse(os.path.join(_ASSETS, fname), media_type=media,
                            headers={"Cache-Control": "public, max-age=604800"})

    @app.get("/api/health")
    def health():
        return {"ok": True}

    @app.get("/api/voices")
    def voices():
        try:  # prefer a live catalog, but never let it break the UI
            from google.cloud import texttospeech as t
            client = getattr(engine, "_get_client", lambda: None)()
            if client is not None:
                out = []
                for v in client.list_voices().voices:
                    lc = v.language_codes[0] if v.language_codes else ""
                    if lc.endswith("-IN"):
                        out.append({"name": v.name, "language_code": lc,
                                    "gender": t.SsmlVoiceGender(v.ssml_gender).name})
                if out:
                    return sorted(out, key=lambda x: (x["language_code"], x["name"]))
        except Exception:
            pass
        return CURATED_VOICES

    @app.post("/api/preview")
    def preview(req: RenderReq):
        buf = _render(req)
        headers = {"X-Duration-Ms": f"{buf.duration_ms:.0f}",
                   "X-Sample-Rate": str(buf.sample_rate)}
        return Response(buf.to_wav_bytes(), media_type="audio/wav", headers=headers)

    @app.post("/api/generate")
    def generate(req: RenderReq):
        buf = _render(req)
        pcm = buf.to_pcm16()
        headers = {
            "Content-Disposition": 'attachment; filename="utterance.pcm"',
            "X-Duration-Ms": f"{buf.duration_ms:.0f}",
            "X-Sample-Rate": str(buf.sample_rate),
            "X-Byte-Length": str(len(pcm)),
        }
        return Response(pcm, media_type="application/octet-stream", headers=headers)

    @app.post("/api/send-to-agent")
    async def send_to_agent(req: SendReq):
        buf, note = _render_for_agent(req)  # text → speech; 400/502 on failure
        try:
            result = await stream_to_agent(
                buf, url=req.agent_url, user_id=req.user_id,
                ready_timeout=req.ready_timeout, turn_timeout=req.turn_timeout,
                lead_silence_s=req.lead_silence_s,
                trail_silence_s=req.trail_silence_s, debug=req.debug)
        except HTTPException:
            raise
        except Exception as e:  # connection refused / timeout / protocol error
            return JSONResponse(status_code=502,
                                content={"detail": f"agent error: {e!r}"})
        if note:
            result["render_note"] = note
        return JSONResponse(result)

    # ── Multi-turn sessions ────────────────────────────────────────────────
    # A live /live_stream socket can't be reopened per HTTP request, so we keep the
    # adapter alive in this registry between requests, keyed by an opaque id the
    # browser holds. Idle sockets are reaped so a closed tab can't leak them.
    _SESSIONS: dict = {}
    IDLE_TIMEOUT = 600.0    # seconds a session may sit idle before auto-close
    MAX_SESSIONS = 8        # cap concurrent live sockets from this Studio

    async def _reap():
        for sid in [s for s, v in _SESSIONS.items() if v.idle_s() > IDLE_TIMEOUT]:
            sess = _SESSIONS.pop(sid, None)
            if sess is not None:
                try:
                    await sess.close()
                except Exception:
                    pass

    @app.post("/api/session/start")
    async def session_start(req: SessionStartReq):
        import uuid

        from .voice_agent import VoiceAgentAdapter
        from .voice_transport import LiveStreamTransport

        await _reap()
        if len(_SESSIONS) >= MAX_SESSIONS:
            raise HTTPException(
                429, f"too many active sessions ({MAX_SESSIONS}); end one first")
        transport = LiveStreamTransport(req.agent_url, user_id=req.user_id,
                                            realtime=True)
        adapter = VoiceAgentAdapter(transport, ready_timeout=req.ready_timeout,
                                    turn_timeout=req.turn_timeout)
        try:
            await adapter.connect()          # handshake + ready gate
        except Exception as e:
            try:
                await adapter.close()
            except Exception:
                pass
            return JSONResponse(status_code=502,
                                content={"detail": f"connect failed: {e!r}"})
        sid = uuid.uuid4().hex[:12]
        _SESSIONS[sid] = _Session(adapter, req.lead_silence_s, req.trail_silence_s)
        return {"session_id": sid, "agent_url": req.agent_url}

    @app.post("/api/session/say")
    async def session_say(req: SessionSayReq):
        await _reap()
        sess = _SESSIONS.get(req.session_id)
        if sess is None:
            raise HTTPException(404, "no such session (expired?) — start a new one")
        buf, note = _render_for_agent(req)  # text → speech; raises 400/502
        async with sess.lock:               # one turn at a time per socket
            try:
                result = await sess.say(buf, req.text, debug=req.debug)
                if note:
                    result["render_note"] = note
            except Exception as e:
                # A dead socket won't recover — drop the session so the UI resets.
                _SESSIONS.pop(req.session_id, None)
                try:
                    await sess.close()
                except Exception:
                    pass
                return JSONResponse(status_code=502,
                                    content={"detail": f"agent error: {e!r}",
                                             "session_dead": True})
        return JSONResponse(result)

    @app.post("/api/session/end")
    async def session_end(req: SessionEndReq):
        sess = _SESSIONS.pop(req.session_id, None)
        if sess is None:
            return {"ok": True, "note": "already ended"}
        turns = sess.turn_count
        try:
            await sess.close()
        except Exception:
            pass
        return {"ok": True, "turns": turns}

    return app


def serve(host: str = "127.0.0.1", port: int = 8770) -> None:
    import uvicorn
    print(f"Agentmark Voice Studio → http://{host}:{port}")
    uvicorn.run(create_app(), host=host, port=port, log_level="info")


_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="icon" href="/favicon-32.png" sizes="32x32" type="image/png">
<link rel="icon" href="/favicon-16.png" sizes="16x16" type="image/png">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="shortcut icon" href="/favicon.ico">
<title>Agentmark Voice Studio</title>
<style>
  :root{--bg:#0f1420;--card:#1a2030;--ink:#e7ecf3;--mut:#8b97ab;--acc:#5b8cff;--line:#2a3346}
  *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--ink);
    font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
  .wrap{max-width:760px;margin:0 auto;padding:28px 18px}
  h1{font-size:20px;margin:0 0 2px} .sub{color:var(--mut);margin:0 0 20px;font-size:13px}
  .card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin-bottom:16px}
  label{display:block;font-size:12px;color:var(--mut);margin:0 0 5px;text-transform:uppercase;letter-spacing:.04em}
  textarea,select,input{width:100%;background:#0d1220;color:var(--ink);border:1px solid var(--line);
    border-radius:8px;padding:10px;font:inherit}
  textarea{min-height:80px;resize:vertical}
  .row{display:flex;gap:12px;flex-wrap:wrap} .row>div{flex:1;min-width:130px}
  .val{color:var(--acc);font-variant-numeric:tabular-nums}
  button{background:var(--acc);color:#fff;border:0;border-radius:8px;padding:11px 18px;
    font:inherit;font-weight:600;cursor:pointer} button.ghost{background:#232c40;color:var(--ink)}
  button:disabled{opacity:.5;cursor:not-allowed}
  .actions{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
  audio{width:100%;margin-top:12px} .meta{color:var(--mut);font-size:13px;margin-left:auto}
  .err{color:#ff6b6b;font-size:13px;margin-top:8px;min-height:18px}
  .resp{margin:6px 0;font-size:14px} .resp b{color:var(--mut);font-weight:600}
  .tools{color:var(--acc);font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
  .meta2{color:var(--mut);font-size:12px;font-variant-numeric:tabular-nums}
  #agenturl{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px}
  .chk{display:flex;align-items:center;gap:6px;text-transform:none;letter-spacing:0;
    color:var(--ink);font-size:13px;margin:0} .chk input{width:auto}
  .events{background:#0d1220;border:1px solid var(--line);border-radius:8px;padding:10px;
    font:12px/1.55 ui-monospace,SFMono-Regular,Menlo,monospace;white-space:pre-wrap;
    overflow-x:auto;color:var(--mut);margin:6px 0 0}
  .pill{font-size:11px;padding:2px 8px;border-radius:20px;background:#232c40;color:var(--mut)}
  .pill.live{background:#123a24;color:#5be08a}
  #convo{max-height:360px;overflow-y:auto;margin-top:12px;border-top:1px solid var(--line);padding-top:12px}
  #convo .you{color:var(--ink)} #convo .sys{color:var(--mut);font-size:12px;font-style:italic}
  #convo .turn{margin:0 0 12px}
  .note{color:#e0b45b;font-size:12px;margin:3px 0}
</style></head><body><div class="wrap">
  <h1>🎙️ Agentmark Voice Studio</h1>
  <p class="sub">Author a caller utterance → speech (persona) → noise → raw .pcm for the voice agent.</p>

  <div class="card">
    <label for="text">Utterance text</label>
    <textarea id="text" placeholder="e.g. फोटो खींचो… or: What do you see in front of me?">Can you take a photo of this whiteboard?</textarea>
  </div>

  <div class="card">
    <div class="row">
      <div><label>Voice / persona</label><select id="voice"></select></div>
      <div><label>Speaking rate <span class="val" id="rateV">1.0</span></label>
        <input type="range" id="rate" min="0.5" max="2" step="0.05" value="1"></div>
      <div><label>Pitch <span class="val" id="pitchV">0</span></label>
        <input type="range" id="pitch" min="-10" max="10" step="1" value="0"></div>
    </div>
    <div class="row" style="margin-top:14px">
      <div><label>Base sample rate (Hz)</label>
        <select id="sr"><option>8000</option><option selected>16000</option><option>24000</option></select></div>
      <div><label>Noise</label>
        <select id="noise"><option value="none">clean</option><option value="white">white</option>
          <option value="telephony">telephony (8k)</option></select></div>
      <div><label>SNR (dB) <span class="val" id="snrV">20</span></label>
        <input type="range" id="snr" min="0" max="40" step="1" value="20"></div>
    </div>
  </div>

  <div class="card">
    <label for="agenturl">Agent /live_stream URL</label>
    <input id="agenturl" value="ws://localhost:2005/live_stream"
           placeholder="ws://&lt;host&gt;:2005/live_stream">
    <div class="actions" style="margin-top:14px">
      <button id="preview">▶ Preview</button>
      <button id="download" class="ghost">⬇ Download .pcm</button>
      <button id="send">↦ Send to agent</button>
      <label class="chk"><input type="checkbox" id="debug"> raw events</label>
      <span class="meta" id="meta"></span>
    </div>
    <audio id="player" controls></audio>
    <div class="err" id="err"></div>
  </div>

  <div class="card" id="result" style="display:none"></div>

  <div class="card">
    <div class="actions">
      <button id="startSess" class="ghost">▶ Start session</button>
      <button id="sendTurn" disabled>➤ Send turn</button>
      <button id="endSess" class="ghost" disabled>■ End</button>
      <span class="pill" id="sessMeta">no active session</span>
    </div>
    <p class="sub" style="margin:10px 0 0">Multi-turn: one persistent
      <code>/live_stream</code> session. Each “Send turn” streams the utterance +
      voice/noise above into the <em>same</em> conversation — so confirm-then-act
      flows work (e.g. “take a photo” → agent asks → “yes”).</p>
    <div id="convo" style="display:none"></div>
  </div>

<script>
const $=id=>document.getElementById(id);
for(const [s,v] of [["rate","rateV"],["pitch","pitchV"],["snr","snrV"]])
  $(s).oninput=()=>$(v).textContent=$(s).value;
let VOICES=[];
fetch("/api/voices").then(r=>r.json()).then(vs=>{VOICES=vs;
  $("voice").innerHTML=vs.map((v,i)=>`<option value="${i}">${v.name} · ${v.gender[0]}</option>`).join("");});
function body(){const v=VOICES[$("voice").value]||{};return{
  text:$("text").value,language_code:v.language_code||"en-IN",voice:v.name||"en-IN-Neural2-A",
  gender:v.gender||"FEMALE",speaking_rate:+$("rate").value,pitch:+$("pitch").value,
  sample_rate:+$("sr").value,noise_kind:$("noise").value,snr_db:+$("snr").value};}
async function call(path){
  $("err").textContent="";
  const r=await fetch(path,{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify(body())});
  if(!r.ok){let d;try{d=(await r.json()).detail}catch{d=r.statusText};$("err").textContent="⚠ "+d;return null;}
  return r;}
const player=$("player"); let lastURL=null;
// If the <audio> element itself fails (decode/format/network), say so plainly
// instead of leaving a silent, dead player.
player.addEventListener("error",()=>{
  const codes={1:"fetch aborted",2:"network error",3:"decode error",4:"format not supported"};
  const c=(player.error&&player.error.code)||0;
  $("err").textContent="⚠ player error: "+(codes[c]||("code "+c))+" — try ⬇ Download to verify the file.";});
$("preview").onclick=async()=>{
  const btn=$("preview"),old=btn.textContent; btn.disabled=true; btn.textContent="… rendering";
  const r=await call("/api/preview"); btn.disabled=false; btn.textContent=old;
  if(!r)return;
  const b=await r.blob();
  if(lastURL)URL.revokeObjectURL(lastURL);           // don't leak old blobs
  lastURL=URL.createObjectURL(b); player.src=lastURL; player.load();
  $("meta").textContent=`${r.headers.get("X-Duration-Ms")} ms · ${r.headers.get("X-Sample-Rate")} Hz · ${b.size} B`;
  // play() after an await loses the click gesture, so browsers may block autoplay.
  // Report the real reason; the visible <audio controls> ▶ always works as fallback.
  try{ await player.play(); $("err").textContent="🔊 Playing… (if silent, check tab/system volume)"; }
  catch(e){ $("err").textContent="🔊 Loaded — press ▶ on the player below to listen ("+e.name+")."; }};
$("download").onclick=async()=>{const r=await call("/api/generate");if(!r)return;
  const b=await r.blob();const a=document.createElement("a");a.href=URL.createObjectURL(b);
  a.download="utterance.pcm";a.click();
  $("meta").textContent=`${r.headers.get("X-Byte-Length")} bytes · ${r.headers.get("X-Sample-Rate")} Hz raw PCM16`;};
function esc(s){return (s==null?"":String(s)).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));}
function ms(v){return v==null?"—":Math.round(v)+"ms";}
function renderResult(d){
  const tools=(d.tool_calls||[]).map(t=>`${t.name}(${JSON.stringify(t.arguments)})`).join(", ")||"— none —";
  const m=d.metrics||{};
  let ev="";
  if(d.events&&d.events.length){
    const lines=d.events.map(e=>{
      if(e.tool)return `[${e.kind}] tool=${e.tool}`;
      if(e.text)return `[${e.kind} final=${e.is_final}] ${e.text}`;
      if(e.audio_bytes)return `[${e.kind}] ${e.audio_bytes}B audio`;
      return `[${e.kind}]`;}).join("\n");
    ev=`<div class="resp"><b>raw events</b> — what /live_stream sent (${d.events.length})</div>`+
       `<div class="events">${esc(lines)}</div>`;
  }
  const notes=(d.render_note?`<div class="note">✎ ${esc(d.render_note)}</div>`:"")
    +(d.note?`<div class="note">⚠ ${esc(d.note)}</div>`:"");
  $("result").style.display="block";
  $("result").innerHTML=`<label>Agent response</label>
    <div class="resp"><b>transcript</b> — ${esc(d.transcript)||"(no transcript)"}</div>
    <div class="resp"><b>tool calls</b> — <span class="tools">${esc(tools)}</span></div>
    <div class="resp meta2">latency ${ms(m.response_latency_ms)} · ttfa ${ms(m.time_to_first_audio_ms)} · dead-air ${ms(m.max_dead_air_ms)} · agent-audio ${ms(m.agent_audio_ms)}${m.interrupted?" · ⚡barge-in":""}</div>
    ${notes}${ev}`;
}
$("send").onclick=async()=>{
  $("err").textContent=""; $("result").style.display="none";
  $("send").disabled=true; const label=$("send").textContent; $("send").textContent="↦ streaming…";
  try{
    const b={...body(), agent_url:$("agenturl").value, debug:$("debug").checked};
    const r=await fetch("/api/send-to-agent",{method:"POST",
      headers:{"content-type":"application/json"},body:JSON.stringify(b)});
    let d; try{d=await r.json()}catch{d={}}
    if(!r.ok){$("err").textContent="⚠ "+(d.detail||r.statusText);return;}
    renderResult(d);
  }catch(e){$("err").textContent="⚠ "+e;}
  finally{$("send").disabled=false; $("send").textContent=label;}
};

// ── Multi-turn session ──────────────────────────────────────────────────
let SESSION=null, TURNS=0;
function sessUI(){
  const on=!!SESSION;
  $("startSess").disabled=on; $("sendTurn").disabled=!on; $("endSess").disabled=!on;
  const p=$("sessMeta");
  p.textContent = on ? `live · ${SESSION} · ${TURNS} turn${TURNS===1?"":"s"}` : "no active session";
  p.className = "pill"+(on?" live":"");
}
function addConvo(cls,html){
  const d=document.createElement("div"); d.className=cls; d.innerHTML=html;
  const c=$("convo"); c.appendChild(d); c.scrollTop=c.scrollHeight;
}
function addAgentTurn(d){
  const tools=(d.tool_calls||[]).map(t=>`${t.name}(${JSON.stringify(t.arguments)})`).join(", ");
  const m=d.metrics||{};
  let ev="";
  if(d.events&&d.events.length){
    const lines=d.events.map(e=>e.tool?`[${e.kind}] tool=${e.tool}`
      :e.text?`[${e.kind} final=${e.is_final}] ${e.text}`
      :e.audio_bytes?`[${e.kind}] ${e.audio_bytes}B audio`:`[${e.kind}]`).join("\n");
    ev=`<div class="events">${esc(lines)}</div>`;
  }
  const notes=(d.render_note?`<div class="note">✎ ${esc(d.render_note)}</div>`:"")
    +(d.note?`<div class="note">⚠ ${esc(d.note)}</div>`:"");
  addConvo("turn",
    `<div class="resp"><b>agent</b> — ${esc(d.transcript)||"(no transcript)"}</div>`+
    (tools?`<div class="resp"><span class="tools">${esc(tools)}</span></div>`:"")+
    `<div class="resp meta2">latency ${ms(m.response_latency_ms)} · ttfa ${ms(m.time_to_first_audio_ms)} · dead-air ${ms(m.max_dead_air_ms)} · agent-audio ${ms(m.agent_audio_ms)}${m.interrupted?" · ⚡barge-in":""}</div>`+notes+ev);
}
$("startSess").onclick=async()=>{
  $("err").textContent=""; $("startSess").disabled=true; $("startSess").textContent="… connecting";
  try{
    const r=await fetch("/api/session/start",{method:"POST",
      headers:{"content-type":"application/json"},
      body:JSON.stringify({agent_url:$("agenturl").value})});
    let d; try{d=await r.json()}catch{d={}}
    if(!r.ok){$("err").textContent="⚠ "+(d.detail||r.statusText); SESSION=null; sessUI(); return;}
    SESSION=d.session_id; TURNS=0;
    $("convo").style.display="block"; $("convo").innerHTML="";
    addConvo("sys",`— session started → ${esc(d.agent_url)} —`);
  }catch(e){$("err").textContent="⚠ "+e; SESSION=null;}
  finally{$("startSess").textContent="▶ Start session"; sessUI();}
};
$("sendTurn").onclick=async()=>{
  if(!SESSION)return;
  const text=$("text").value.trim();
  if(!text){$("err").textContent="⚠ utterance text is required";return;}
  $("err").textContent=""; $("sendTurn").disabled=true; $("sendTurn").textContent="➤ streaming…";
  addConvo("resp",`<span class="you"><b>you</b> — ${esc(text)}</span>`);
  try{
    const b={...body(), session_id:SESSION, debug:$("debug").checked};
    const r=await fetch("/api/session/say",{method:"POST",
      headers:{"content-type":"application/json"},body:JSON.stringify(b)});
    let d; try{d=await r.json()}catch{d={}}
    if(!r.ok){
      addConvo("sys",`⚠ ${esc(d.detail||r.statusText)}`);
      if(r.status===404||d.session_dead){SESSION=null; addConvo("sys","— session ended —");}
      return;
    }
    TURNS=d.turn||(TURNS+1);
    addAgentTurn(d);
  }catch(e){$("err").textContent="⚠ "+e;}
  finally{$("sendTurn").textContent="➤ Send turn"; sessUI();}
};
$("endSess").onclick=async()=>{
  if(!SESSION)return;
  const sid=SESSION; SESSION=null; sessUI();
  try{await fetch("/api/session/end",{method:"POST",
    headers:{"content-type":"application/json"},body:JSON.stringify({session_id:sid})});}catch(e){}
  addConvo("sys","— session ended —");
};
sessUI();
</script></div></body></html>"""
