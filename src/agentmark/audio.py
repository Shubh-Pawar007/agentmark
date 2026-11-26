"""Audio primitives for the reality loop — pure numpy, no cloud.

An ``AudioBuffer`` is mono float32 samples in [-1, 1] plus a sample rate. This is
the working representation; convert to/from raw PCM16 (what the agent ingests)
and WAV (what a browser can play) at the edges.

The processing here is what keeps the build plan's promise: *never test only on
clean studio audio*. You can resample to any base rate, inject white noise at a
target SNR, band-limit to telephony (8 kHz), or mix in a background clip.
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

PCM16_MAX = 32767


@dataclass
class AudioBuffer:
    samples: np.ndarray            # float32, mono, range [-1, 1]
    sample_rate: int

    def __post_init__(self) -> None:
        self.samples = np.asarray(self.samples, dtype=np.float32).reshape(-1)

    @property
    def duration_ms(self) -> float:
        return len(self.samples) / self.sample_rate * 1000.0

    # -- PCM16 (raw, headerless — the agent's `audio/pcm;rate=N` format) ------
    def to_pcm16(self) -> bytes:
        clipped = np.clip(self.samples, -1.0, 1.0)
        return (clipped * PCM16_MAX).astype("<i2").tobytes()

    @classmethod
    def from_pcm16(cls, data: bytes, sample_rate: int) -> "AudioBuffer":
        arr = np.frombuffer(data, dtype="<i2").astype(np.float32) / PCM16_MAX
        return cls(arr, sample_rate)

    # -- WAV (for previewing in a browser / listening) -----------------------
    def to_wav_bytes(self) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            w.writeframes(self.to_pcm16())
        return buf.getvalue()

    @classmethod
    def from_wav_bytes(cls, data: bytes) -> "AudioBuffer":
        with wave.open(io.BytesIO(data), "rb") as w:
            rate, n, sw, ch = (w.getframerate(), w.getnframes(),
                               w.getsampwidth(), w.getnchannels())
            frames = w.readframes(n)
        dtype = {1: np.int8, 2: np.int16, 4: np.int32}[sw]
        arr = np.frombuffer(frames, dtype=dtype).astype(np.float32)
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        return cls(arr / float(np.iinfo(dtype).max), rate)

    # -- file helpers ---------------------------------------------------------
    def save_pcm(self, path: str) -> None:
        with open(path, "wb") as f:
            f.write(self.to_pcm16())

    def save_wav(self, path: str) -> None:
        with open(path, "wb") as f:
            f.write(self.to_wav_bytes())


def resample(buf: AudioBuffer, target_rate: int) -> AudioBuffer:
    if buf.sample_rate == target_rate or len(buf.samples) == 0:
        return AudioBuffer(buf.samples, target_rate)
    n_out = max(1, round(len(buf.samples) * target_rate / buf.sample_rate))
    x_old = np.linspace(0.0, 1.0, len(buf.samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return AudioBuffer(np.interp(x_new, x_old, buf.samples).astype(np.float32),
                       target_rate)


def merge_conversation(segments: list, target_rate: int = 16000):
    """Lay a sequence of ``(speaker, AudioBuffer)`` turns onto ONE timeline.

    Turns are sequential (the caller speaks, then the agent, then the caller…),
    so each speaker's own track carries its turns in order with SILENCE where the
    other is talking. Returns ``(user_track, agent_track, mixed)`` — three
    equal-length ``AudioBuffer``s at ``target_rate`` — where ``mixed`` is the
    sample-wise sum (Int16-clipped) of the two, i.e. the full call recording.

    Mirrors the dashboard's audio-merger (resample everything to a
    common rate → silence-pad each stream to equal length → sum with clipping),
    minus the OGG/Opus (de)muxing since our clips are already raw PCM/WAV.
    ``speaker`` == ``"agent"`` lands on the agent track; every other label
    (e.g. ``"user"``) lands on the user track."""
    resampled = [(who, resample(buf, target_rate).samples) for who, buf in segments]
    total = sum(len(s) for _, s in resampled)
    user = np.zeros(total, dtype=np.float32)
    agent = np.zeros(total, dtype=np.float32)
    off = 0
    for who, s in resampled:
        track = agent if who == "agent" else user
        track[off:off + len(s)] = s
        off += len(s)
    mixed = np.clip(user + agent, -1.0, 1.0).astype(np.float32)
    return (AudioBuffer(user, target_rate),
            AudioBuffer(agent, target_rate),
            AudioBuffer(mixed, target_rate))


@dataclass
class NoiseConfig:
    kind: str = "none"               # none | white | telephony | background
    snr_db: float = 20.0             # lower = noisier
    background_path: Optional[str] = None
    seed: Optional[int] = 0          # fixed by default → reproducible audio


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


def add_white_noise(buf: AudioBuffer, snr_db: float,
                    seed: Optional[int] = 0) -> AudioBuffer:
    rng = np.random.default_rng(seed)
    sig_power = np.mean(buf.samples ** 2)
    if sig_power <= 0:
        return buf
    noise_power = sig_power / (10 ** (snr_db / 10.0))
    noise = rng.standard_normal(len(buf.samples)) * np.sqrt(noise_power)
    return AudioBuffer(buf.samples + noise.astype(np.float32), buf.sample_rate)


def to_telephony(buf: AudioBuffer) -> AudioBuffer:
    """Band-limit like a phone line: resample 8 kHz down and back up."""
    narrow = resample(buf, 8000)
    return resample(narrow, buf.sample_rate)


def mix_background(buf: AudioBuffer, background: AudioBuffer,
                   snr_db: float) -> AudioBuffer:
    bg = resample(background, buf.sample_rate).samples
    if len(bg) == 0:
        return buf
    reps = int(np.ceil(len(buf.samples) / len(bg)))
    bg = np.tile(bg, reps)[: len(buf.samples)]
    sig_rms, bg_rms = _rms(buf.samples), _rms(bg)
    if bg_rms == 0 or sig_rms == 0:
        return buf
    target_bg_rms = sig_rms / (10 ** (snr_db / 20.0))
    bg = bg * (target_bg_rms / bg_rms)
    return AudioBuffer(buf.samples + bg.astype(np.float32), buf.sample_rate)


def apply_noise(buf: AudioBuffer, cfg: NoiseConfig) -> AudioBuffer:
    if cfg.kind == "none":
        return buf
    if cfg.kind == "white":
        return add_white_noise(buf, cfg.snr_db, cfg.seed)
    if cfg.kind == "telephony":
        return add_white_noise(to_telephony(buf), cfg.snr_db, cfg.seed)
    if cfg.kind == "background":
        if not cfg.background_path:
            raise ValueError("background noise requires background_path")
        bg = AudioBuffer.from_wav_bytes(open(cfg.background_path, "rb").read())
        return mix_background(buf, bg, cfg.snr_db)
    raise ValueError(f"unknown noise kind: {cfg.kind!r}")
