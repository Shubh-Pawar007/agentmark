"""Text-to-speech layer — turns a QA-authored line into speech audio.

Mirrors the ``llm.py`` pattern: a small interface with pluggable backends.
  * ``GoogleCloudTTS`` — in-stack (same GCP service account as Vertex/Gemini),
    outputs LINEAR16 (PCM16) at a configurable sample rate. Default live backend.
  * ``ScriptedTTS`` — deterministic synthetic tone, zero-dependency/zero-cloud,
    for offline tests and UI smoke runs.

``render()`` is the one call the Web UI / CLI use: text + voice + noise → an
``AudioBuffer`` ready to write as ``.pcm`` or stream to the agent.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .audio import AudioBuffer, NoiseConfig, apply_noise, resample
from .config import get_settings


@dataclass
class VoiceProfile:
    """A persona's voice. Maps directly onto Cloud TTS voice selection."""
    language_code: str = "en-IN"
    name: str = "en-IN-Neural2-A"
    gender: str = "FEMALE"           # FEMALE | MALE | NEUTRAL
    speaking_rate: float = 1.0       # 0.25 – 4.0
    pitch: float = 0.0               # -20.0 – 20.0 semitones


class TTS(ABC):
    @abstractmethod
    def synthesize(self, text: str, voice: VoiceProfile,
                   sample_rate: int) -> AudioBuffer: ...


class ScriptedTTS(TTS):
    """Deterministic tone whose length scales with the text — no cloud, no keys.
    Pitch/rate nudge the tone so different voices produce different audio."""

    def synthesize(self, text: str, voice: VoiceProfile,
                   sample_rate: int) -> AudioBuffer:
        words = max(1, len(text.split()))
        duration_s = (words / 2.5) / max(0.25, voice.speaking_rate)  # ~2.5 wps
        n = int(sample_rate * duration_s)
        t = np.arange(n) / sample_rate
        freq = 180.0 * (2 ** (voice.pitch / 12.0))
        samples = 0.2 * np.sin(2 * np.pi * freq * t).astype(np.float32)
        return AudioBuffer(samples, sample_rate)


class GoogleCloudTTS(TTS):
    def __init__(self) -> None:
        self._client = None  # lazy

    def _get_client(self):
        if self._client is None:
            try:
                from google.cloud import texttospeech
            except ImportError as e:  # pragma: no cover
                raise ImportError("GoogleCloudTTS needs google-cloud-texttospeech: "
                                  "pip install 'agentmark-agent-testing[voice]'") from e
            get_settings()  # ensure .env → GOOGLE_APPLICATION_CREDENTIALS exported
            self._client = texttospeech.TextToSpeechClient()
        return self._client

    def synthesize(self, text: str, voice: VoiceProfile,
                   sample_rate: int) -> AudioBuffer:
        from google.cloud import texttospeech as t
        gender = getattr(t.SsmlVoiceGender, voice.gender.upper(),
                         t.SsmlVoiceGender.NEUTRAL)
        resp = self._get_client().synthesize_speech(
            input=t.SynthesisInput(text=text),
            voice=t.VoiceSelectionParams(language_code=voice.language_code,
                                         name=voice.name, ssml_gender=gender),
            audio_config=t.AudioConfig(
                audio_encoding=t.AudioEncoding.LINEAR16,
                sample_rate_hertz=sample_rate,
                speaking_rate=voice.speaking_rate, pitch=voice.pitch),
        )
        # Cloud TTS LINEAR16 comes wrapped in a WAV container — unwrap to samples.
        return AudioBuffer.from_wav_bytes(resp.audio_content)


def default_tts() -> TTS:
    return GoogleCloudTTS()


def render(text: str, voice: Optional[VoiceProfile] = None,
           sample_rate: Optional[int] = None, noise: Optional[NoiseConfig] = None,
           tts: Optional[TTS] = None) -> AudioBuffer:
    """Author → audio: synthesize `text` in `voice`, resample to `sample_rate`,
    then inject `noise`. Returns an AudioBuffer (`.to_pcm16()` for the agent)."""
    settings = get_settings()
    voice = voice or VoiceProfile(language_code=settings.tts_language,
                                  name=settings.tts_voice)
    sample_rate = sample_rate or settings.tts_sample_rate
    engine = tts or default_tts()

    buf = engine.synthesize(text, voice, sample_rate)
    if buf.sample_rate != sample_rate:
        buf = resample(buf, sample_rate)
    if noise:
        buf = apply_noise(buf, noise)
    return buf
