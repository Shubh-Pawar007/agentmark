# Agentmark — Installation & Usage Guide

Agentmark is a Python package (`agentmark-agent-testing`) that ships a `agentmark`
command-line tool. It is **not published to PyPI** — it's distributed from this
git repository. This guide covers installing it from git, configuring it, and the
commands you'll actually run.

> **New to Python tooling?** Mental map: `pip` ≈ `npm`, `pyproject.toml` ≈
> `package.json`, a **virtualenv** ≈ a per-project `node_modules`, and install
> "extras" like `[voice]` ≈ optional dependency groups. Installing from this repo
> is the equivalent of `npm install git+https://…` — not `npm install <name>`.

---

## 1. Prerequisites

| Need | Why | Notes |
|------|-----|-------|
| **Python ≥ 3.9** | runtime | `python3 --version` |
| **pip** + **venv** | install & isolate | ship with Python 3 |
| **git** | fetch the source | or download a zip of the repo |
| **GCP service-account key** | Google TTS + the Gemini judge | only for the `[voice]` / `[live]` features — the offline demo needs none |

---

## 2. Install

Pick **one** of the three ways. All of them give you the `agentmark` command.

### A) Install directly from git (recommended for other devs)

No clone needed — pip fetches and builds it. Replace the URL with this repo's:

```bash
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate

pip install "agentmark-agent-testing[voice,live] @ git+https://<GIT_HOST>/agentmark.git@main"
```

- `@main` pins a branch/tag/commit (optional).
- `[voice,live]` are the extras (see §3). Use `[voice]` alone if you don't need
  the Gemini judge, or drop the brackets for the bare core.
- SSH works too: `... @ git+ssh://git@<GIT_HOST>/agentmark.git`.

### B) Clone, then editable install (recommended for working *on* Agentmark)

Editable (`-e`) is like `npm link` — your code edits take effect without reinstalling.

```bash
git clone https://<GIT_HOST>/agentmark.git
cd agentmark
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[voice,live,dev]"
```

### C) Pin it in another project's requirements

Add one line to that project's `requirements.txt`:

```
agentmark-agent-testing[voice] @ git+https://<GIT_HOST>/agentmark.git@main
```

Then `pip install -r requirements.txt`.

---

## 3. Install extras (choose what you need)

| Extra | Pulls in | Enables |
|-------|----------|---------|
| *(none)* | core only | text-loop scenarios with your own agent + assertions |
| `[live]` | `google-genai` | Gemini persona-simulator, **LLM judge**, scenario auto-generation |
| `[voice]` | `google-cloud-texttospeech`, `google-cloud-speech`, `opuslib`, `numpy`, `pillow`, `fastapi`, `uvicorn` | **voice loop**, Voice Studio web UI, TTS, STT + Opus decode (gateway path), vision |
| `[whisper]` | `faster-whisper` | local STT backend (`AGENTMARK_STT_BACKEND=whisper`) — better on accented/Hindi audio, runs offline |
| `[dev]` | `pytest` | run the test suite |
| `[litellm]` | `litellm` | optional provider-agnostic LLM backend |

> `opuslib` needs the system `libopus` (e.g. `apt-get install libopus0` /
> `brew install opus`). It's only exercised on the deployed-gateway path.

Combine freely: `pip install -e ".[voice,live,dev]"`.

---

## 4. Configure (`.env`)

Only needed for the `[live]` (Gemini) and `[voice]` (Google TTS) features. Copy
the committed template and fill it in:

```bash
cp .env.example .env
```

Key settings (the real OS environment always overrides `.env`, so CI can inject them):

```ini
# Auth — a GCP service-account key via Application Default Credentials.
# Path may be relative to this .env file.
GOOGLE_APPLICATION_CREDENTIALS=./service-account.json
GOOGLE_GENAI_USE_VERTEXAI=true
GOOGLE_CLOUD_PROJECT=your-gcp-project
GOOGLE_CLOUD_LOCATION=us-central1

# Which models play the caller and the judge.
AGENTMARK_SIMULATOR_MODEL=gemini-2.5-flash
AGENTMARK_JUDGE_MODEL=gemini-2.5-flash
AGENTMARK_SIMULATOR_TEMPERATURE=0.9

# Voice / TTS defaults (agent ingests audio/pcm;rate=16000 — keep 16000).
AGENTMARK_TTS_LANGUAGE=en-IN
AGENTMARK_TTS_VOICE=en-IN-Neural2-A
AGENTMARK_TTS_SAMPLE_RATE=16000

# STT — recover the agent transcript from audio on the gateway path.
AGENTMARK_STT_BACKEND=google          # google (Cloud Speech) | whisper (local, needs [whisper])
AGENTMARK_STT_LANGUAGE=en-IN
# AGENTMARK_WHISPER_MODEL=small       # whisper backend only: model size / device / compute
# AGENTMARK_WHISPER_DEVICE=cpu
# AGENTMARK_WHISPER_COMPUTE_TYPE=int8

# Endpoints — direct host vs the SSO gateway (real client path; see VOICE_TESTS_VIA_GATEWAY.md).
AGENTMARK_LIVE_URL=ws://localhost:2005/live_stream
AGENTMARK_GATEWAY_URL=ws://localhost:8500/
# AGENTMARK_GATEWAY_TOKEN=              # SSO access JWT (dev/qa) for the gateway path

# Optional persistence location for run history (dashboard).
# AGENTMARK_DB=~/.agentmark/runs.db
```

The service account needs **Vertex AI** (Gemini), **Cloud Text-to-Speech**, and —
for the gateway STT path with `AGENTMARK_STT_BACKEND=google` — **Cloud Speech-to-Text** access.

---

## 5. Verify the install

```bash
agentmark version          # prints the installed version
agentmark --help           # lists all commands

# offline smoke test — no creds, no cloud:
agentmark run examples/refund_tools.py -v

# if you installed [dev], run the suite:
pytest -q
```

If `agentmark` isn't found, your virtualenv isn't active (`source .venv/bin/activate`)
or its `bin/` isn't on `PATH`.

---

## 6. Usage — the `agentmark` commands

| Command | What it does |
|---------|--------------|
| `agentmark run <file.py> [-v]` | Run the scenarios defined in a Python file → PASS/FAIL report |
| `agentmark gen <spec.(py\|json)> -n N [--coverage] [-o out.json]` | Auto-generate a scenario suite from an agent's prompt + tools (needs `[live]`) |
| `agentmark sweep <suite.py> --runs N [--workers W] [--resume]` | Run a suite many times, concurrently → pass-rate distribution |
| `agentmark ingest <call.json> [--suite S]` | Normalize a recorded production call into a trace and evaluate it |
| `agentmark serve` | Launch the **web dashboard** (browse run history, failures) |
| `agentmark voice serve [--host H] [--port P]` | Launch the **Voice Studio** UI (author audio + drive a live agent, single-shot & multi-turn) — default `http://127.0.0.1:8770` |
| `agentmark voice synth "<text>" [--voice V] [--rate R] [--noise …] -o out.pcm` | Render one utterance to a raw `.pcm` (headless/CI) |
| `agentmark voice chat --url ws://<host>/live_stream [--voice] [--noise] [--save]` | Interactive: type a line → spoken to a live agent → transcript, tool calls, metrics |

---

## 7. Common workflows

**Just explore an agent in the browser (no scenarios):**
```bash
agentmark voice serve                 # open http://127.0.0.1:8770, type, hit send
```

**Write & run a text-loop test** — `agentmark run` executes **every module-level
`Scenario`** in the file. A scenario is a small declarative spec:
```python
# my_test.py
from agentmark import Scenario, ScriptedSimulator

# picked up automatically — no list to export
refund_happy = Scenario(
    id="refund/happy",
    description="Agent looks up the order, then refunds the exact total.",
    agent=my_agent,                                   # your AgentAdapter (HTTP/local)
    simulator=ScriptedSimulator(["Refund my order #A1", "yes, please"]),
    checks=lambda e: (
        e.tool_called("lookup_order"),
        e.tool_call_order(["lookup_order", "issue_refund"]),
        e.no_tool_errors(),
    ),
)
```
```bash
agentmark run my_test.py -v
```
Use `ScriptedSimulator([...])` for fixed caller lines, or `LLMSimulator` with a
`Persona` (needs `[live]`) for an unscripted synthetic caller. See `examples/` for
full, runnable scenarios to copy from.

**Point it at a live voice agent (reality loop):**
```bash
agentmark voice chat --url ws://<host>:2005/live_stream --voice en-IN-Neural2-A
# or run the packaged regression suite:
python scenarios/live_voice.py ws://<host>:2005/live_stream --junit live.junit.xml
```

**Use it in CI** — every runner emits JUnit XML + a non-zero exit on failure:
```bash
agentmark sweep scenarios/live_voice.py --runs 10 --junit results.xml || exit 1
```

---

## 8. Update / uninstall

```bash
# git-installed (§2A/C): re-run the install to pull the latest
pip install --upgrade "agentmark-agent-testing[voice,live] @ git+https://<GIT_HOST>/agentmark.git@main"

# editable clone (§2B): just pull
git pull                    # code changes are live; re-run pip install only if deps changed

pip uninstall agentmark-agent-testing
```

---

## 9. Troubleshooting

| Symptom | Fix |
|---------|-----|
| `agentmark: command not found` | Activate the venv (`source .venv/bin/activate`). |
| `ModuleNotFoundError: google.genai` / `google.cloud.texttospeech` | Missing extra — reinstall with `[live]` / `[voice]`. |
| Auth / permission errors on TTS or Gemini | Check `GOOGLE_APPLICATION_CREDENTIALS` path and that the SA has Vertex AI + Cloud TTS access. |
| Voice agent returns nothing for short words like "yes" | The agent's VAD drops sub-~1s utterances — use a fuller phrase; the Voice Studio auto-stretches them. |
| `pip install git+…` fails on the `#egg=` form | Use the PEP 508 form shown here: `"name[extras] @ git+https://…"`. |

---

See **`docs/AGENTMARK.md`** for the full concept/architecture reference and
**`README.md`** for a feature overview.
