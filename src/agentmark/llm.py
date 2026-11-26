"""Model-agnostic LLM layer (sim + judge share it).

Backends:
  * ``ScriptedLLM`` — deterministic, zero-dependency, zero-network. Powers the
    offline demo and CI.
  * ``GeminiBackend`` — Google Gemini via **Vertex AI**, matching a standard
    voice stack (SSO): ``genai.Client(vertexai=True, ...)``,
    project ``your-gcp-project``, region ``us-central1``, service-account auth.
    This is the default live backend.
  * ``LiteLLMBackend`` — kept for provider-agnostic experiments; optional.

Config (project, location, credentials, model names) comes from ``config.py`` /
``.env``. Live backends construct their client lazily on first ``complete()`` so
importing a scenario file never requires credentials.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Optional

from .config import Settings, get_settings


class LLM(ABC):
    @abstractmethod
    def complete(self, messages: list[dict], **kw: Any) -> str: ...

    def complete_json(self, messages: list[dict], **kw: Any) -> Any:
        """Complete and parse the first JSON object/array out of the reply."""
        raw = self.complete(messages, **kw)
        return _extract_json(raw)


class ScriptedLLM(LLM):
    """Returns queued responses in order. Raises once exhausted so a test that
    makes more calls than expected fails loudly instead of hanging."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self._i = 0

    def complete(self, messages: list[dict], **kw: Any) -> str:
        if self._i >= len(self._responses):
            raise RuntimeError("ScriptedLLM exhausted: more completions requested "
                               "than scripted")
        r = self._responses[self._i]
        self._i += 1
        return r


class GeminiBackend(LLM):
    """Gemini through Vertex AI, using google-genai (``pip install '...[live]'``).

    Mirrors ``voice_host``'s ``gemini_client.py``: Vertex mode, project +
    location from config, ADC via the service-account key. Messages use the
    OpenAI-style ``{"role","content"}`` shape; we translate to genai ``contents``
    + ``system_instruction`` here.
    """

    def __init__(self, model: Optional[str] = None, project: Optional[str] = None,
                 location: Optional[str] = None, use_vertexai: Optional[bool] = None,
                 temperature: Optional[float] = None, **gen_params: Any):
        s = get_settings()
        self.model = model or s.simulator_model
        self.project = project or s.project
        self.location = location or s.location
        self.use_vertexai = s.use_vertexai if use_vertexai is None else use_vertexai
        self.temperature = temperature
        self.gen_params = gen_params
        self._client = None  # built lazily

    def _get_client(self):
        if self._client is None:
            try:
                from google import genai
            except ImportError as e:  # pragma: no cover - env dependent
                raise ImportError(
                    "GeminiBackend needs google-genai: pip install "
                    "'agentmark-agent-testing[live]'") from e
            if self.use_vertexai:
                self._client = genai.Client(vertexai=True, project=self.project,
                                            location=self.location)
            else:
                self._client = genai.Client()  # API-key mode via GOOGLE_API_KEY
        return self._client

    def complete(self, messages: list[dict], **kw: Any) -> str:
        from google.genai import types

        system, contents = _to_genai_contents(messages)
        cfg_kwargs: dict[str, Any] = {**self.gen_params}
        if system:
            cfg_kwargs["system_instruction"] = system
        temp = kw.pop("temperature", self.temperature)
        if temp is not None:
            cfg_kwargs["temperature"] = temp
        config = types.GenerateContentConfig(**cfg_kwargs) if cfg_kwargs else None

        resp = self._get_client().models.generate_content(
            model=self.model, contents=contents, config=config)
        return resp.text or ""


class LiteLLMBackend(LLM):
    def __init__(self, model: str, **params: Any):
        try:
            import litellm  # noqa: F401
        except ImportError as e:  # pragma: no cover - env dependent
            raise ImportError(
                "LiteLLMBackend needs litellm: pip install litellm") from e
        self.model = model
        self.params = params

    def complete(self, messages: list[dict], **kw: Any) -> str:  # pragma: no cover
        import litellm
        resp = litellm.completion(model=self.model, messages=messages,
                                  **{**self.params, **kw})
        return resp["choices"][0]["message"]["content"] or ""


# ── factory / convenience builders ───────────────────────────────────────────

def get_llm(model: Optional[str] = None, responses: Optional[list[str]] = None,
            provider: str = "gemini", **params: Any) -> LLM:
    """Build an LLM. Scripted if `responses` given; else Gemini (default) or
    another provider."""
    if responses is not None:
        return ScriptedLLM(responses)
    if provider == "gemini":
        return GeminiBackend(model=model, **params)
    if provider == "litellm":
        if not model:
            raise ValueError("litellm provider needs a model name")
        return LiteLLMBackend(model, **params)
    raise ValueError(f"unknown provider: {provider!r}")


def simulator_llm(settings: Optional[Settings] = None) -> LLM:
    """Gemini configured as the persona simulator (higher temperature)."""
    s = settings or get_settings()
    return GeminiBackend(model=s.simulator_model, temperature=s.simulator_temperature)


def judge_llm(settings: Optional[Settings] = None) -> LLM:
    """Gemini configured as the judge (low temperature for stable grading)."""
    s = settings or get_settings()
    return GeminiBackend(model=s.judge_model, temperature=0.0)


# ── message translation ──────────────────────────────────────────────────────

def _to_genai_contents(messages: list[dict]) -> tuple[str, list[dict]]:
    """OpenAI-style messages → (system_instruction, genai contents).

    genai roles are only 'user' and 'model'; 'assistant' maps to 'model' and
    'system' is pulled out as system_instruction (concatenated if multiple).
    """
    system_parts: list[str] = []
    contents: list[dict] = []
    for m in messages:
        role = m.get("role", "user")
        text = m.get("content", "") or ""
        if role == "system":
            if text:
                system_parts.append(text)
            continue
        genai_role = "model" if role in ("assistant", "model") else "user"
        contents.append({"role": genai_role, "parts": [{"text": text}]})
    return "\n\n".join(system_parts), contents


def _extract_json(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}|\[.*\]", raw, re.DOTALL)
    if m:
        return json.loads(m.group(0))
    raise ValueError(f"no JSON found in LLM reply: {raw!r}")
