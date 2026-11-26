"""Offline tests for config loading and Gemini message translation.

No network / no google-genai client construction here — just the pure logic.
"""

import os

from agentmark.config import get_settings, load_dotenv
from agentmark.llm import _to_genai_contents


def test_dotenv_loads_repo_env():
    # conftest puts the repo root on the path; .env lives there.
    settings = get_settings(reload=True)
    assert settings.project == "your-gcp-project"
    assert settings.location == "us-central1"
    assert settings.use_vertexai is True
    assert settings.simulator_model.startswith("gemini")


def test_credentials_path_resolved_absolute():
    load_dotenv(override=True)
    cred = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
    assert os.path.isabs(cred)
    assert cred.endswith("service-account.json")


def test_os_env_wins_over_dotenv():
    os.environ["GOOGLE_CLOUD_PROJECT"] = "override-project"
    try:
        assert get_settings(reload=True).project == "override-project"
    finally:
        os.environ["GOOGLE_CLOUD_PROJECT"] = "your-gcp-project"


def test_message_translation_pulls_system_out():
    system, contents = _to_genai_contents([
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "bye"},
    ])
    assert system == "be terse"
    assert [c["role"] for c in contents] == ["user", "model", "user"]
    assert contents[0]["parts"][0]["text"] == "hi"


def test_message_translation_concats_multiple_system():
    system, _ = _to_genai_contents([
        {"role": "system", "content": "rule one"},
        {"role": "system", "content": "rule two"},
        {"role": "user", "content": "hi"},
    ])
    assert "rule one" in system and "rule two" in system
