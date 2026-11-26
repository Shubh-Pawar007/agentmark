"""Voice Studio page smoke tests — guard the inline HTML/JS the browser runs.

A single JS syntax error in ``_PAGE`` silently breaks the *entire* script, so
the voice-persona dropdown never populates and Preview/Send never wire up — none
of which the server-side tests notice. These tests parse the served ``<script>``
and check the wiring so that class of regression can't ship again.

Runs fully offline via TestClient + ScriptedTTS (no cloud, no live agent).
"""

from __future__ import annotations

import re
import shutil
import subprocess

from fastapi.testclient import TestClient

from agentmark.studio import create_app
from agentmark.tts import ScriptedTTS


def _client() -> TestClient:
    return TestClient(create_app(tts=ScriptedTTS()))


def _script(html: str) -> str:
    m = re.search(r"<script>(.*?)</script>", html, re.S)
    assert m, "page has no <script> block"
    return m.group(1)


def _newline_in_quoted_string(js: str) -> int:
    """Return the index of a raw newline inside a '…'/\"…\" literal, else -1.

    This is exactly the bug that bit us: a non-raw Python template turned an
    escaped ``\\n`` into a real newline, producing an unterminated string.
    The scanner skips //-, /*…*/- comments and backtick templates (which may
    legally span lines) so it doesn't false-positive on the real page.
    """
    i, n = 0, len(js)
    while i < n:
        c = js[i]
        if c == "/" and i + 1 < n and js[i + 1] == "/":            # line comment
            j = js.find("\n", i)
            i = n if j == -1 else j
        elif c == "/" and i + 1 < n and js[i + 1] == "*":          # block comment
            j = js.find("*/", i + 2)
            i = n if j == -1 else j + 2
        elif c == "`":                                             # template literal
            i += 1
            while i < n and js[i] != "`":
                if js[i] == "\\":
                    i += 2
                elif js[i] == "$" and i + 1 < n and js[i + 1] == "{":
                    depth, i = 1, i + 2                            # skip ${ … }
                    while i < n and depth:
                        depth += (js[i] == "{") - (js[i] == "}")
                        i += 1
                else:
                    i += 1
            i += 1
        elif c in "'\"":                                           # string literal
            q, i = c, i + 1
            while i < n:
                if js[i] == "\\":
                    i += 2
                elif js[i] == "\n":
                    return i                                       # the bug
                elif js[i] == q:
                    i += 1
                    break
                else:
                    i += 1
            else:
                return i                                           # unterminated at EOF
        else:
            i += 1
    return -1


def test_page_script_parses():
    js = _script(_client().get("/").text)

    # Dependency-free guard for the exact regression (always runs).
    bad = _newline_in_quoted_string(js)
    assert bad == -1, f"raw newline inside a JS string near: {js[max(0, bad-40):bad+1]!r}"

    # Stronger, authoritative check when a JS engine is available.
    node = shutil.which("node")
    if node:
        proc = subprocess.run([node, "--check", "-"], input=js,
                              capture_output=True, text=True)
        assert proc.returncode == 0, f"node --check failed:\n{proc.stderr}"


def test_page_wires_up_voice_dropdown_and_controls():
    js = _script(_client().get("/").text)
    assert '"/api/voices"' in js, "page must fetch the voice catalog"
    assert 'getElementById' in js
    assert '"voice"' in js and 'innerHTML' in js, "voice <select> must be populated"
    for el in ('"preview"', '"send"', '"download"'):
        assert f'{el}).onclick' in js, f"button {el} has no handler"


def test_api_voices_nonempty_and_wellformed():
    """The dropdown source: must be a non-empty list of {name,language_code,gender}
    so the client-side .map() can't blow up (offline → CURATED_VOICES fallback)."""
    voices = _client().get("/api/voices").json()
    assert isinstance(voices, list) and voices, "no voices → empty dropdown"
    for v in voices:
        assert v.get("name") and v.get("language_code") and v.get("gender"), v


def test_page_has_icon_links():
    html = _client().get("/").text
    assert 'rel="apple-touch-icon"' in html
    assert "/favicon.svg" in html
