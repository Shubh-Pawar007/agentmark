"""Configuration — a tiny, dependency-free ``.env`` loader plus typed settings.

Design goals:
  * The core stays dependency-free (no python-dotenv): we parse ``.env`` ourselves.
  * The real OS environment always wins over ``.env`` (12-factor friendly; CI can
    override without editing files).
  * A relative ``GOOGLE_APPLICATION_CREDENTIALS`` is resolved against the ``.env``
    location and exported so Google's ADC picks it up automatically.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_TRUE = {"1", "true", "yes", "on"}
_loaded_from: Optional[Path] = None


def _find_dotenv(start: Optional[Path] = None) -> Optional[Path]:
    """Walk up from `start` (or cwd) looking for a `.env`."""
    here = (start or Path.cwd()).resolve()
    for d in [here, *here.parents]:
        candidate = d / ".env"
        if candidate.is_file():
            return candidate
    return None


def load_dotenv(path: Optional[str] = None, override: bool = False) -> Optional[Path]:
    """Load KEY=VALUE lines from a `.env`. OS env wins unless `override=True`."""
    global _loaded_from
    dotenv = Path(path) if path else _find_dotenv()
    if not dotenv or not dotenv.is_file():
        return None

    for raw in dotenv.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if override or key not in os.environ:
            os.environ[key] = value

    # Resolve a relative credentials path against the .env dir, then export it
    # so google-genai / ADC find it without any caller wiring.
    cred = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if cred and not os.path.isabs(cred):
        resolved = (dotenv.parent / cred).resolve()
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(resolved)

    _loaded_from = dotenv
    return dotenv


@dataclass
class Settings:
    use_vertexai: bool = True
    project: Optional[str] = None
    location: str = "us-central1"
    credentials_path: Optional[str] = None
    simulator_model: str = "gemini-2.5-flash"
    judge_model: str = "gemini-2.5-flash"
    simulator_temperature: float = 0.9
    # Phase 3 — voice / TTS defaults
    tts_language: str = "en-IN"
    tts_voice: str = "en-IN-Neural2-A"
    tts_sample_rate: int = 16000
    # STT — recover the agent transcript from audio (gateway path, reality loop)
    stt_language: str = "en-IN"
    stt_backend: str = "google"                # google | whisper
    whisper_model: str = "small"               # faster-whisper model size
    whisper_device: str = "cpu"                # cpu | cuda
    whisper_compute_type: str = "int8"         # int8 | float16 | float32
    # Direct-to-host + via-gateway endpoints and gateway auth (real client path)
    live_url: str = "ws://localhost:2005/live_stream"
    gateway_url: str = "ws://localhost:8500/"
    gateway_token: Optional[str] = None          # SSO access JWT (dev/qa)
    client_id: str = "agentmark_tester"
    voice_character: str = "m"                  # m | f

    @property
    def dotenv_path(self) -> Optional[Path]:
        return _loaded_from


def get_settings(reload: bool = False) -> Settings:
    """Load `.env` (once) and read Agentmark settings from the environment."""
    if reload or _loaded_from is None:
        load_dotenv()
    env = os.environ
    return Settings(
        use_vertexai=env.get("GOOGLE_GENAI_USE_VERTEXAI", "true").lower() in _TRUE,
        project=env.get("GOOGLE_CLOUD_PROJECT"),
        location=env.get("GOOGLE_CLOUD_LOCATION", "us-central1"),
        credentials_path=env.get("GOOGLE_APPLICATION_CREDENTIALS"),
        simulator_model=env.get("AGENTMARK_SIMULATOR_MODEL", "gemini-2.5-flash"),
        judge_model=env.get("AGENTMARK_JUDGE_MODEL", "gemini-2.5-flash"),
        simulator_temperature=float(env.get("AGENTMARK_SIMULATOR_TEMPERATURE", "0.9")),
        tts_language=env.get("AGENTMARK_TTS_LANGUAGE", "en-IN"),
        tts_voice=env.get("AGENTMARK_TTS_VOICE", "en-IN-Neural2-A"),
        tts_sample_rate=int(env.get("AGENTMARK_TTS_SAMPLE_RATE", "16000")),
        stt_language=env.get("AGENTMARK_STT_LANGUAGE", "en-IN"),
        stt_backend=env.get("AGENTMARK_STT_BACKEND", "google"),
        whisper_model=env.get("AGENTMARK_WHISPER_MODEL", "small"),
        whisper_device=env.get("AGENTMARK_WHISPER_DEVICE", "cpu"),
        whisper_compute_type=env.get("AGENTMARK_WHISPER_COMPUTE_TYPE", "int8"),
        live_url=env.get("AGENTMARK_LIVE_URL", "ws://localhost:2005/live_stream"),
        gateway_url=env.get("AGENTMARK_GATEWAY_URL", "ws://localhost:8500/"),
        gateway_token=env.get("AGENTMARK_GATEWAY_TOKEN"),
        client_id=env.get("AGENTMARK_CLIENT_ID", "agentmark_tester"),
        voice_character=env.get("AGENTMARK_VOICE_CHARACTER", "m"),
    )
