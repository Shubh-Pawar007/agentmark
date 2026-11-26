"""Phase 3 voice tests — audio engine, TTS render pipeline, Studio API (offline)."""

import numpy as np

from agentmark import AudioBuffer, NoiseConfig, ScriptedTTS, VoiceProfile, render
from agentmark.audio import add_white_noise, apply_noise, resample, to_telephony


# ── AudioBuffer round-trips ───────────────────────────────────────────────────
def test_pcm16_roundtrip_is_lossless_enough():
    sr = 16000
    t = np.arange(sr) / sr
    buf = AudioBuffer(0.5 * np.sin(2 * np.pi * 220 * t), sr)
    back = AudioBuffer.from_pcm16(buf.to_pcm16(), sr)
    assert len(back.samples) == len(buf.samples)
    assert np.max(np.abs(back.samples - buf.samples)) < 1e-3  # 16-bit quantization


def test_pcm16_is_raw_headerless_16bit():
    buf = AudioBuffer(np.zeros(100, dtype=np.float32), 16000)
    pcm = buf.to_pcm16()
    assert pcm[:4] != b"RIFF"          # no WAV header
    assert len(pcm) == 100 * 2         # int16 mono


def test_wav_roundtrip():
    buf = AudioBuffer(np.linspace(-0.5, 0.5, 800, dtype=np.float32), 16000)
    back = AudioBuffer.from_wav_bytes(buf.to_wav_bytes())
    assert back.sample_rate == 16000 and len(back.samples) == 800


# ── processing ────────────────────────────────────────────────────────────────
def test_resample_changes_length_and_rate():
    buf = AudioBuffer(np.zeros(16000, dtype=np.float32), 16000)
    down = resample(buf, 8000)
    assert down.sample_rate == 8000
    assert abs(len(down.samples) - 8000) <= 1


def test_white_noise_lowers_snr_and_is_reproducible():
    sr = 16000
    t = np.arange(sr) / sr
    clean = AudioBuffer(0.5 * np.sin(2 * np.pi * 300 * t), sr)
    a = add_white_noise(clean, snr_db=10, seed=1)
    b = add_white_noise(clean, snr_db=10, seed=1)
    assert np.array_equal(a.samples, b.samples)          # deterministic
    assert np.mean((a.samples - clean.samples) ** 2) > 0  # noise added


def test_telephony_preserves_rate_and_length():
    buf = AudioBuffer(np.random.default_rng(0).standard_normal(16000) * 0.1, 16000)
    tel = to_telephony(buf)
    assert tel.sample_rate == 16000
    assert abs(len(tel.samples) - 16000) <= 2


def test_apply_noise_none_is_passthrough():
    buf = AudioBuffer(np.ones(50, dtype=np.float32) * 0.3, 16000)
    out = apply_noise(buf, NoiseConfig(kind="none"))
    assert np.array_equal(out.samples, buf.samples)


# ── render pipeline with the offline TTS ──────────────────────────────────────
def test_render_offline_produces_pcm_at_requested_rate():
    buf = render("take a photo of this", voice=VoiceProfile(),
                 sample_rate=16000, tts=ScriptedTTS())
    assert buf.sample_rate == 16000
    assert len(buf.to_pcm16()) > 0
    assert buf.duration_ms > 0


def test_render_respects_custom_base_rate():
    buf = render("hello", sample_rate=8000, tts=ScriptedTTS())
    assert buf.sample_rate == 8000


# ── Voice Studio API (offline, scripted TTS) ──────────────────────────────────
def _client():
    from fastapi.testclient import TestClient
    from agentmark.studio import create_app
    return TestClient(create_app(tts=ScriptedTTS()))


def test_studio_index_and_health():
    c = _client()
    assert c.get("/").status_code == 200
    assert c.get("/api/health").json() == {"ok": True}


def test_studio_preview_returns_wav():
    c = _client()
    r = c.post("/api/preview", json={"text": "फोटो खींचो", "sample_rate": 16000})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert r.content[:4] == b"RIFF"
    assert int(r.headers["X-Sample-Rate"]) == 16000


def test_studio_generate_returns_raw_pcm():
    c = _client()
    r = c.post("/api/generate", json={"text": "what do you see", "sample_rate": 16000})
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/octet-stream"
    assert r.content[:4] != b"RIFF"                       # raw, headerless
    assert int(r.headers["X-Byte-Length"]) == len(r.content)


def test_studio_empty_text_is_rejected():
    c = _client()
    assert c.post("/api/preview", json={"text": "  "}).status_code == 400


def test_studio_send_to_agent_is_implemented():
    c = _client()
    # endpoint is now wired (no longer a 501 stub); an unreachable agent must be
    # reported as a 502, not crash. (Dead port so no live agent is contacted.)
    r = c.post("/api/send-to-agent",
               json={"text": "hi", "agent_url": "ws://127.0.0.1:1/live_stream",
                     "ready_timeout": 1, "turn_timeout": 1})
    assert r.status_code == 502
    assert "agent error" in r.json()["detail"]
