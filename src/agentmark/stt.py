"""Speech-to-text layer — recovers the agent's transcript from its returned audio.

Mirrors ``tts.py``: a small interface with pluggable backends.
  * ``GoogleCloudSTT`` — in-stack (same GCP service account as Vertex/Gemini/TTS),
    LINEAR16 (PCM16) in. Default live backend.
  * ``ScriptedSTT`` — deterministic, zero-dependency/zero-cloud, for offline tests
    and mock runs (it returns canned text per call, since silent mock audio carries
    no words to transcribe).

Why this exists: the **gateway path** (``GatewayTransport``) does not forward the
host agent's transcript to the client — a real device client only receives audio.
To keep every text assertion and the LLM judge working over that path, we STT the
agent's audio back into a transcript (the true "reality loop"). Transports set
``provides_transcript = False`` when the caller must do this.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, List, Optional, Union

from .config import get_settings


class STT(ABC):
    @abstractmethod
    def transcribe(self, pcm: bytes, sample_rate: int,
                   language_code: str = "en-IN") -> str:
        """Return the recognized text for raw PCM16 mono audio (best effort — an
        empty string when nothing is recognized)."""


class ScriptedSTT(STT):
    """Deterministic STT for offline tests. Give it either a list of texts
    (returned in call order) or a callable ``(pcm, sample_rate) -> str``. When the
    supply is exhausted it returns ``""`` — mirroring "no speech recognized"."""

    def __init__(self, texts: Union[List[str], Callable[[bytes, int], str]]):
        self._fn: Callable[[bytes, int], str]
        if callable(texts):
            self._fn = texts
        else:
            seq = list(texts)
            self._i = 0

            def _next(_pcm: bytes, _rate: int) -> str:
                if self._i < len(seq):
                    out = seq[self._i]
                    self._i += 1
                    return out
                return ""
            self._fn = _next

    def transcribe(self, pcm: bytes, sample_rate: int,
                   language_code: str = "en-IN") -> str:
        return self._fn(pcm, sample_rate)


class GoogleCloudSTT(STT):
    """Google Cloud Speech-to-Text. Uses the same ADC/service account the rest of
    the stack uses (resolved from ``.env`` by ``get_settings``)."""

    def __init__(self, model: str = "default") -> None:
        self._client = None  # lazy
        self.model = model

    def _get_client(self):
        if self._client is None:
            try:
                from google.cloud import speech
            except ImportError as e:  # pragma: no cover
                raise ImportError("GoogleCloudSTT needs google-cloud-speech: "
                                  "pip install 'agentmark-agent-testing[voice]'") from e
            get_settings()  # ensure .env → GOOGLE_APPLICATION_CREDENTIALS exported
            self._client = speech.SpeechClient()
        return self._client

    def transcribe(self, pcm: bytes, sample_rate: int,
                   language_code: str = "en-IN") -> str:
        if not pcm:
            return ""
        from google.cloud import speech as s
        config = s.RecognitionConfig(
            encoding=s.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=int(sample_rate),
            language_code=language_code,
            model=self.model,
            enable_automatic_punctuation=True,
        )
        resp = self._get_client().recognize(
            config=config, audio=s.RecognitionAudio(content=pcm))
        # Concatenate the top alternative of each result segment.
        return " ".join(r.alternatives[0].transcript
                        for r in resp.results if r.alternatives).strip()


class WhisperSTT(STT):
    """Local OpenAI-Whisper via ``faster-whisper`` (CTranslate2 — no torch, no
    cloud). Usually more accurate than cloud STT on accented Indian-English and
    Hindi, and it outputs Hindi in **Devanagari** with automatic language
    detection — so it sidesteps the `en-IN`-romanizes-Hindi problem.

    The model is loaded lazily and reused for the whole run (loading is the
    expensive part). Whisper wants 16 kHz mono float32, so we resample the
    agent's PCM (typically 24 kHz) down first."""

    # Map our BCP-47-ish codes (en-IN, hi-IN) to Whisper's ISO-639-1 (en, hi).
    def __init__(self, model: str = "small", device: str = "cpu",
                 compute_type: str = "int8"):
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self._model = None  # lazy

    def _get_model(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as e:  # pragma: no cover
                raise ImportError("WhisperSTT needs faster-whisper: "
                                  "pip install 'agentmark-agent-testing[whisper]'") from e
            self._model = WhisperModel(self.model_name, device=self.device,
                                       compute_type=self.compute_type)
        return self._model

    def transcribe(self, pcm: bytes, sample_rate: int,
                   language_code: str = "en-IN") -> str:
        if not pcm:
            return ""
        import numpy as np
        from .audio import AudioBuffer, resample
        buf = AudioBuffer.from_pcm16(pcm, sample_rate)
        if buf.sample_rate != 16000:            # Whisper expects 16 kHz
            buf = resample(buf, 16000)
        audio = np.asarray(buf.samples, dtype=np.float32)
        # A known language beats auto-detect when we have it; "" → auto-detect.
        lang = (language_code or "").split("-")[0].lower() or None
        segments, _ = self._get_model().transcribe(audio, language=lang,
                                                    beam_size=5)
        return " ".join(s.text.strip() for s in segments).strip()


def default_stt() -> STT:
    """The STT backend selected by config: ``AGENTMARK_STT_BACKEND`` = ``google``
    (default) or ``whisper``."""
    settings = get_settings()
    if (settings.stt_backend or "google").lower() == "whisper":
        return WhisperSTT(model=settings.whisper_model,
                          device=settings.whisper_device,
                          compute_type=settings.whisper_compute_type)
    return GoogleCloudSTT()


def transcribe(pcm: bytes, sample_rate: int, language_code: Optional[str] = None,
               stt: Optional[STT] = None) -> str:
    """Convenience: STT ``pcm`` with the configured backend + default language."""
    settings = get_settings()
    engine = stt or default_stt()
    return engine.transcribe(pcm, sample_rate,
                             language_code or settings.stt_language)
