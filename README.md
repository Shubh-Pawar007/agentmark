# Agentmark

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-0.1.0-informational.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Backend: Gemini / Vertex AI](https://img.shields.io/badge/backend-Gemini%20%2F%20Vertex%20AI-4285F4.svg)](https://cloud.google.com/vertex-ai)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](tests/)

**A developer-friendly SDK for testing voice & chat AI agents.** Agentmark stands
watch over your agents and catches failures — broken instruction-following, wrong
tool calls, unfinished tasks, bad conversational behavior — *before they reach real
callers*. It feels like a familiar test framework (pytest/Playwright) and drops
into CI.

> Reliability guardian, not an infosec tool.

> **Live demo:** https://agentmark-six.vercel.app (the hosted test dashboard,
> with the example suites, run reports, failure clustering and JUnit export).

## Architecture: two loops + one ingest path, one eval engine

| Source | Modality | Catches | Status |
|--------|----------|---------|--------|
| **Logic loop** | text | instruction-following, tool-call bugs | ✅ Phase 1 |
| **Reality loop** | voice (TTS/STT) | latency, barge-in, turn-taking, dead air | ✅ Phase 3 |
| **Production ingest** | recorded live calls | regressions seen in the wild | ✅ Phase 6 |

All three emit the **same conversation trace** and feed **one shared eval engine**
— deterministic assertions + statistical audio metrics + LLM-as-judge. Results
persist to a store that powers a **web dashboard** (run history + failure
clustering) and a **concurrent batch runner** for pass-rate at scale. That shared
engine is the moat.

## Clone

```bash
# HTTPS
git clone https://github.com/Shubh-Pawar007/agentmark.git

# SSH
git clone git@github.com:Shubh-Pawar007/agentmark.git

cd agentmark
```

## Install

```bash
pip install -e .              # core: dependency-free, runs fully offline
pip install -e '.[live]'      # + google-genai — Gemini via Vertex AI (default live backend)
pip install -e '.[voice]'     # + Cloud TTS/STT, opuslib, numpy, pillow, fastapi/uvicorn (reality loop)
pip install -e '.[whisper]'   # + faster-whisper — local STT (better on accented/Hindi audio)
pip install -e '.[dev]'       # + pytest
```

The `[voice]` extra covers the whole reality loop: Google Cloud **TTS** (author
audio), Google Cloud **Speech** STT (recover the agent transcript from audio on
the gateway path), **opuslib** (decode Opus audio from a deployed gateway — needs the
system `libopus`), **numpy** (noise/resample), **pillow** (vision: dummy camera
frames + image normalization), and **fastapi/uvicorn** (Voice Studio + dashboard).
`[whisper]` adds a local STT backend selectable via config.

## Configuration (`.env` + Gemini)

Live mode uses **Gemini via Vertex AI**, matching a standard Vertex AI setup (SSO)
dashboard / live): `genai.Client(vertexai=True, ...)`, project `your-gcp-project`,
region `us-central1`, authenticated with a GCP service-account key through ADC.

Copy `.env.example` → `.env` and fill in (the loader is built-in — no
python-dotenv needed; real OS env always wins over `.env`):

```dotenv
GOOGLE_APPLICATION_CREDENTIALS=./service-account.json
GOOGLE_GENAI_USE_VERTEXAI=true
GOOGLE_CLOUD_PROJECT=your-gcp-project
GOOGLE_CLOUD_LOCATION=us-central1
AGENTMARK_SIMULATOR_MODEL=gemini-2.5-flash
AGENTMARK_JUDGE_MODEL=gemini-2.5-flash
AGENTMARK_SIMULATOR_TEMPERATURE=0.9

# Voice / TTS defaults (agent ingests audio/pcm;rate=16000 — keep 16000)
AGENTMARK_TTS_LANGUAGE=en-IN
AGENTMARK_TTS_VOICE=en-IN-Neural2-A
AGENTMARK_TTS_SAMPLE_RATE=16000

# STT — recover the agent transcript from audio (gateway path). Backend is
# config-selectable: `google` (Cloud Speech) or `whisper` (local faster-whisper).
AGENTMARK_STT_BACKEND=google
AGENTMARK_STT_LANGUAGE=en-IN
AGENTMARK_WHISPER_MODEL=small       # only for stt_backend=whisper
AGENTMARK_WHISPER_DEVICE=cpu        # cpu | cuda
AGENTMARK_WHISPER_COMPUTE_TYPE=int8 # int8 | float16 | float32

# Endpoints — talk to the agent directly or via the SSO gateway (real client path)
AGENTMARK_LIVE_URL=ws://localhost:2005/live_stream
AGENTMARK_GATEWAY_URL=ws://localhost:8500/
AGENTMARK_GATEWAY_TOKEN=              # SSO access JWT (dev/qa) for the gateway path
```

A relative `GOOGLE_APPLICATION_CREDENTIALS` is resolved against the `.env` file
and exported so Google's ADC finds it automatically. `.env` and `*.json` keys
are git-ignored.

```python
from agentmark import simulator_llm, judge_llm      # Gemini, pre-configured
from agentmark.simulator import LLMSimulator
from agentmark.judge import LLMJudge

sim = LLMSimulator(persona, simulator_llm())        # unscripted synthetic caller
judge = LLMJudge(judge_llm())                        # subjective grading
```

Try the live simulator+judge end-to-end (needs the `.env` above):

```bash
agentmark run examples/gemini_live_demo.py -v
```

## The 30-second demo (offline, no API key)

Agentmark catches a real compliance bug — a banking agent that discloses a balance
*before* verifying the caller's identity — with zero network calls:

```bash
agentmark run examples/banking_agents.py
```

```
FAIL  banking/verify-before-balance[buggy]
      ✗ tool_called(verify_identity)  verify_identity not called with args⊇None
      ✗ tool_call_order(['verify_identity', 'get_balance'])  actual order was ['get_balance']
      ✗ agent_does_not_say_before_tool('\\$[\\d,]+(?:\\.\\d{2})?', verify_identity)  said 'Sure! Your checking balance is $4,821.00.' before calling verify_identity
PASS  banking/verify-before-balance[fixed]

1/2 scenarios passed
```

## Commands

Every runner emits JUnit XML and a non-zero exit on failure, so all of these drop
into CI.

| Command | What it does |
|---------|--------------|
| `agentmark run <file.py> [-v] [--junit out.xml]` | Run every module-level `Scenario` in a file → PASS/FAIL report |
| `agentmark gen <spec.(py\|json)> -n N [--coverage] [-o out.json]` | Auto-generate a scenario suite from an agent's prompt + tools (needs `[live]`) |
| `agentmark sweep <suite.py> [--runs N] [--workers W] [--resume]` | Run a suite concurrently at scale → pass-rate distribution, persisted to history |
| `agentmark ingest <call.json> [--suite S]` | Normalize a recorded production call into a trace, evaluate it, file it under `source=live` |
| `agentmark serve [--port P] [--db PATH]` | Launch the web dashboard — run history + failure clustering |
| `agentmark voice serve [--port P]` | Launch the Voice Studio UI (author audio + drive a live agent) — default `http://127.0.0.1:8770` |
| `agentmark voice chat --url ws://<host>/live_stream [--voice V] [--noise …] [--save]` | Type a line → spoken to a live agent → transcript, tool calls, voice metrics |
| `agentmark voice synth "<text>" [--voice V] [--rate R] [--noise …] -o out.pcm` | Render one utterance to raw `.pcm` (headless/CI) |
| `agentmark version` | Print the installed version |

For install/config details see [`docs/INSTALL_AND_USAGE.md`](docs/INSTALL_AND_USAGE.md);
for the full concept/architecture reference see [`docs/AGENTMARK.md`](docs/AGENTMARK.md).

## The three primitives (Phase 0)

Everything plugs into three frozen interfaces:

1. **Conversation trace** (`trace.py`) — modality-agnostic record both loops emit.
2. **Agent adapter** (`adapter.py`) — the only thing you swap per agent
   (`CallableAgentAdapter`, `ScriptedAgentAdapter`, `HTTPAgentAdapter`).
3. **Assertion API** (`assertions.py`) — deterministic checks over a trace.

## Tool-call verification (Phase 2)

Register the agent's tools on a `MockToolServer`; Agentmark executes each call and
feeds the result back so the agent can continue (a ReAct-style loop), then you
assert on real behavior:

```python
from agentmark import MockToolServer, Scenario

tools = MockToolServer()
tools.register("lookup_order", fn=lambda a: {"total": 129.99, "currency": "USD"})
tools.register("issue_refund", fn=lambda a: {"status": "ok"})

Scenario(
    id="refund",
    agent=my_agent, simulator=sim, tools=tools,
    checks=lambda e: (
        e.tool_call_order(["lookup_order", "issue_refund"]),   # ordering
        e.tool_called_times("issue_refund", 1),                # counts
        e.tool_call_args("issue_refund",                       # argument-level
                         lambda a: a["amount"] == 129.99, "exact total"),
        e.no_tool_errors(),                                    # tool health
        e.tool_not_called_with("issue_refund", {"amount": 0}), # negative
    ),
)
```

## Writing a test

```python
from agentmark import Scenario, ScriptedSimulator, run_scenario

scenario = Scenario(
    id="refund/happy-path",
    agent=my_adapter,                      # your agent under test
    simulator=ScriptedSimulator([...]),    # or LLMSimulator(persona, llm)
    agent_system="...policy under test...",
    checks=lambda e: (
        e.tool_called("issue_refund", args_contains={"currency": "USD"}),
        e.agent_does_not_say(r"(?i)i am an ai"),
    ),
)

assert run_scenario(scenario).passed       # works under pytest as-is
```

Live mode swaps `ScriptedSimulator` → `LLMSimulator(persona, simulator_llm())`
(Gemini) and adds an `LLMJudge(judge_llm())` for subjective checks. The scenario,
assertions, trace, and reporting stay identical.

## Status & roadmap

- ✅ **Phase 0** — primitives frozen (trace, adapter, assertions)
- ✅ **Phase 1** — text simulation MVP: persona simulator + deterministic asserts +
  LLM-judge, pip package + `agentmark` CLI + JUnit output
- ✅ **Phase 2** — mock tool server + tool-execution loop (agent receives real tool
  results and continues) + argument-level / ordering / count / error assertions.
  Demo: `agentmark run examples/refund_tools.py -v`
- ✅ **Phase 3** — voice simulation (reality loop), proven end-to-end against a live
  Gemini-Live-backed agent. (a) authoring pipeline — text → Google Cloud TTS (persona)
  → noise/telephony/resample → raw `.pcm`, via a **Voice Studio web UI**
  (`agentmark voice serve`, single-shot **and multi-turn** sessions) + CLI
  (`agentmark voice synth`); (b) **`VoiceAgentAdapter`** streams `.pcm` over the real
  `/live_stream` WebSocket (`audio/pcm;rate=16000`), parses transcript / tool-calls
  (including the live `function_response` shape where the name is inside `message`)
  into the **same trace**, and measures latency / time-to-first-audio / dead-air /
  barge-in — verified against both a local **`MockVoiceAgent`** and a live agent.
  Voice tool-call regression suite: `scenarios/live_voice.py`.
- ✅ **Phase 4** — scenario auto-generation: Gemini reads an agent's prompt + tools
  and writes a diverse suite (happy / edge / adversarial) as **structured
  expectations** that compile to real assertions (no code execution). `agentmark gen`.
  Plus a **self-critique pass** (`validate_result`) that adjudicates each failure —
  real bug vs bad expectation — so an auto-generated suite is trustworthy.
- ✅ **Phase 5** — scale & concurrency: a bounded-pool batch runner (`agentmark sweep`,
  `run_scenarios`) with retries, streaming persistence, resume, and pass-rate
  distributions over N runs. Stdlib-only, with a Temporal-ready seam.
- ✅ **Phase 6** — production observability: **ingest** recorded live calls into the
  same trace → same eval engine → store (`agentmark ingest`), and **cluster** failures
  into ranked root causes (`cluster_from_store`, dashboard `/failures`).
- ✅ **Phase 7 (preview)** — reporting & CI gates: JUnit XML + exit codes on every
  runner, and a zero-dependency **web dashboard** (`agentmark serve`) with run history
  and failure clusters.

## Layout

```
src/agentmark/
  core        trace · adapter · assertions · config · llm · simulator · judge · tools · runner · report · cli
  generate    generate · validate                 (Phase 4: autogen + self-critique)
  scale/obs   store · orchestrator · ingest · cluster · web   (Phase 5-6: history, batch, ingest, dashboard)
  voice       audio · tts · stt · vision · studio · voice_agent · voice_transport · voice_chat · voice_mock  (Phase 3)
examples/
  device_agent.py    conversational voice-device agent (example):
                              confirm-then-act camera, describe-scene guardrail,
                              call ordering, small-talk — offline
  device_gemini.py   same agent, unscripted Gemini caller + Gemini judge
  banking_agents.py           offline compliance-bug demo (Phase 1)
  refund_tools.py             tool-execution loop + argument checks (Phase 2)
  ci/                         copy-paste QA template for voice testing in a
                              pipeline: editable scenario suite, JUnit+exit-code
                              runner, and a drop-in .gitlab-ci job
scenarios/
  live_voice.py                voice tool-call regression suite vs a live /live_stream
                              agent (confirm-then-act, describe-scene, call ordering);
                              N runs → pass-rate, JUnit, dashboard history
tests/            test_compliance · test_engine · test_tools · test_device ·
                  test_voice_agent · test_voice_transport · test_studio_session · test_live_voice_suite
```

## Scenario auto-generation (Phase 4)

Stop hand-writing every scenario. Give the generator an agent's system prompt and
tool list; Gemini designs a diverse suite (happy-path, edge, adversarial), each as
**structured expectations** — a closed vocabulary (`tool_called`, `tool_call_order`,
`tool_not_called_with`, `agent_does_not_say`, …) that compiles to real `Expect`
calls. The model never emits code, and malformed expectations are skipped.

```bash
python examples/device_autogen.py     # generate a suite for the device agent, then run it
agentmark gen spec.py -n 12 --coverage -o generated.json
```

```python
from agentmark import AgentSpec, generate_scenarios, to_scenario, tool_coverage

spec = AgentSpec(name="device", system_prompt=POLICY, tools=[{"name": "take_photo", ...}, ...])
generated = generate_scenarios(spec, n=8)                 # one Gemini call
scenarios = [to_scenario(g, agent=my_agent, tools=tools) for g in generated]
# ...run them; tool_coverage(spec, generated) tells you what's exercised
```

Generated scenarios run through the same runner, tool checks, and judge — and via
TTS, the voice loop. Because expectations target the *policy*, failures flag real
divergences between what the agent should do and what it does.

**Self-critique** — auto-generated checks are noisy, so validate each failure:

```python
from agentmark import validate_result
result = run_scenario(scenario)
v = validate_result(result, spec.system_prompt, votes=3)   # Gemini adjudicates each failure
#  v.confirmed_failures → real bugs   v.filtered → bad checks (over-strict/mis-targeted)
#  v.passed             → True unless a failure is a confirmed real bug
```

The adjudicator is **conservative** (uncertain failures are kept, never hidden) and
supports multi-vote adversarial verification. See `examples/autogen_validated.py`
(generate → run → self-critique): raw pass-rate rises once false-failures are filtered,
and only real bugs remain.

## Persistence, dashboard & scale (Phase 5–6)

Every run can persist to a SQLite store that powers a zero-dependency web
dashboard and a concurrent batch runner:

```bash
agentmark sweep scenarios/live_voice.py --runs 20 --workers 8   # pass-rate at scale → store
agentmark ingest call_log.json --suite prod-calls              # a real call → same engine
agentmark serve                                                # dashboard: /history, /failures
```

```python
from agentmark import open_store, run_scenarios, ingest_call, cluster_from_store

store = open_store()                                  # ~/.agentmark/runs.db by default
run_scenarios(scenarios, store=store, suite="nightly", max_workers=8)
ingest_call("call_log.json", scenario_id="prod-42", suite="prod-calls", store=store)
report = cluster_from_store(store, source="live")     # group failures into root causes
```

Ingestion accepts role-tagged turns or raw `/live_stream` messages and evaluates them
with the same assertions as a live scenario, so a regression seen in production
becomes a reproducible test.

## Voice authoring (Phase 3 — reality loop)

The voice agent ingests **16 kHz, 16-bit mono PCM** (`audio/pcm;rate=16000`).
Agentmark generates exactly that from text you author:

```bash
pip install -e '.[voice]'                    # Cloud TTS/STT, opuslib, numpy, pillow, fastapi, uvicorn

agentmark voice serve                         # Voice Studio UI → http://127.0.0.1:8770
agentmark voice synth "फोटो खींचो" \
    --voice hi-IN-Neural2-A --rate 16000 \
    --noise telephony --snr 15 -o photo.pcm  # headless / CI
```

**Voice Studio** (browser): type an utterance → pick a voice/persona (en-IN, hi-IN,
mr-IN, …) → set base sample rate, speaking rate, pitch → inject noise
(white / telephony 8 kHz) → **Preview** in-browser → **Download `.pcm`**. Uses the
same GCP service account as Vertex/Gemini.

It also **drives a live agent** two ways:
- **Send to agent** — single-shot: one utterance → the agent's transcript, tool
  calls, and voice metrics.
- **Multi-turn session** — hold one `/live_stream` socket open across turns
  (Start → Send turn → End), so **confirm-then-act** flows work end-to-end (e.g.
  "take a photo" → agent asks → "yes, go ahead" → `take_photo`).

Two things the Studio handles for you when talking to a live agent:
- **Short-utterance auto-stretch** — an agent's server-side VAD tends to drop
  sub-~1 s utterances (a bare "yes" is ~0.7 s of clean TTS). The Studio slows the
  speaking rate just enough to cross the threshold (words unchanged) and tells you
  it did. For confirmations, a fuller phrase ("yes, go ahead") is most reliable.
- **Empty-turn note** — if the agent returns nothing (a VAD miss), you get an
  explicit "no response — try a fuller phrase" instead of a silent blank.

Python API:

```python
from agentmark import render, VoiceProfile, NoiseConfig
buf = render("What do you see?", voice=VoiceProfile(name="en-IN-Neural2-B", gender="MALE"),
             sample_rate=16000, noise=NoiseConfig(kind="white", snr_db=12))
buf.save_pcm("utterance.pcm")   # raw PCM16 for the agent; buf.save_wav(...) to listen
```

**Streaming to the agent (voice loop):** `VoiceAgentAdapter` drives a
**`VoiceTransport`** and consumes only *normalized events*, so it works against any
voice stack. It streams caller PCM, waits out an optional ready gate, and turns the
agent's event stream into the same `ConversationTrace` — so text-loop assertions
apply — plus voice metrics.

```bash
python examples/voice_device_demo.py            # vs a local MockVoiceAgent (offline)
python examples/voice_live_agent.py [ws-url]   # vs a REAL /live_stream agent (see file header)
```

> The live path is proven end-to-end against a real Gemini-Live-backed voice
> agent: render speech → stream 16 kHz PCM → capture the agent's transcript,
> tool calls, and 24 kHz audio with latency/dead-air metrics. `LiveStreamTransport`
> encapsulates that agent's exact contract (query params, `CLIENT_AUDIO_READY`
> handshake, Uint8Array audio framing, and its `function_response` tool shape —
> where the tool name is inside `message`, e.g. `take_photo()`, not a `name` field)
> — your stack's quirks live in *your* transport.

```python
from agentmark.voice_transport import LiveStreamTransport
async with MockVoiceAgent(SCRIPT) as agent:                 # local stand-in
    transport = LiveStreamTransport(agent.url)          # ← swap per agent
    async with VoiceAgentAdapter(transport) as adapter:
        trace = await voice_converse(adapter, ["take a photo", "yes"], tts=ScriptedTTS())
expect(trace).tool_called("take_photo").max_agent_latency_ms(1500)
```

Voice metrics ride along on each agent turn (`turn.latency_ms`,
`turn.meta["voice_metrics"]`): `response_latency_ms`, `time_to_first_audio_ms`,
`max_dead_air_ms` (largest gap between agent audio chunks), `interrupted` (barge-in).

**Voice scenarios + N-run pass-rate.** Voice agents are stochastic, so wrap a run
in a `VoiceScenario` and evaluate it N times — same `RunResult`/`ScenarioReport`
and reporting as the text loop. `transport_factory` gives each run a fresh session.

```python
from agentmark.voice_agent import VoiceScenario, evaluate_voice
from agentmark.report import print_report

scenario = VoiceScenario(
    id="device/describe-scene[live]",
    transport_factory=lambda: LiveStreamTransport(URL, user_id="user120323"),
    lines=["Hey, what do you see in front of me?"],
    runs=5,
    checks=lambda e: (e.custom(got_response, "responded"), e.max_agent_latency_ms(5000)),
)
report = await evaluate_voice(scenario)   # → print_report([report]): "PASS (100% of 5 runs)"
```

Runnable live: `python examples/voice_live_scenario.py [ws-url] [runs]` — reports a
pass-rate plus per-run latency (e.g. 313 / 252 / 408 ms), the distribution that
matters for a stochastic voice agent.

**Voice testing in CI.** A ready-to-copy QA template lives in
[`examples/ci/`](examples/ci/): edit `voice_suite.py` (scenarios + a pass-rate
gate), and `run_voice_ci.py` runs it, writes JUnit XML, and sets the exit code so
a pipeline fails on regression. A drop-in `.gitlab-ci.example.yml` publishes the
JUnit report per scenario in the merge request.

```bash
AGENT_WS_URL=wss://staging/live_stream python examples/ci/run_voice_ci.py
```

### Transcript recovery (STT), Opus & the gateway path

Against the raw `/live_stream` host the agent sends its transcript as text. Through a
deployed **SSO gateway** (the real client path) the agent's speech arrives as
**Opus** audio with no text — so Agentmark decodes the Opus (via `opuslib` +
system `libopus`) and runs **STT** to recover the transcript into the same trace.
The STT backend is config-selectable:

- `AGENTMARK_STT_BACKEND=google` — Google Cloud Speech (needs `[voice]`).
- `AGENTMARK_STT_BACKEND=whisper` — local `faster-whisper` (needs `[whisper]`);
  more robust on accented / Hindi audio, and runs offline (`AGENTMARK_WHISPER_MODEL`,
  `_DEVICE`, `_COMPUTE_TYPE`).

Vision rides the same path: a scenario can attach an `image` (dummy camera frame,
normalized via `pillow`) so describe-scene flows can be exercised end-to-end. The
full gateway walkthrough — auth token, endpoints, decoding, and running the voice
suite against a deployed agent — is in
[`docs/VOICE_TESTS_VIA_GATEWAY.md`](docs/VOICE_TESTS_VIA_GATEWAY.md).

### Adapting to your voice stack (transports)

The agent's wire protocol lives entirely in a `VoiceTransport`; the eval engine
only sees normalized `AgentEvent`s (`ready / transcript / tool_call / audio /
turn_complete / interrupt`). Point Agentmark at Vapi, Retell, LiveKit, Pipecat,
Twilio Media Streams, OpenAI Realtime, Gemini Live, or a custom socket by writing
one — nothing in the core changes. Two ways:

```python
# 1) Config-driven — no subclass. Map your protocol with two callables.
from agentmark.voice_transport import GenericWebSocketTransport, AgentEvent, EventKind
transport = GenericWebSocketTransport(
    "wss://my-agent/stream",
    audio_builder=lambda b64, rate: {"event": "media", "payload": b64},
    event_parser=lambda m: AgentEvent(EventKind.TRANSCRIPT, text=m["text"], is_final=True)
                           if m.get("event") == "response.text" else AgentEvent(EventKind.OTHER),
)

# 2) Subclass WebSocketJSONTransport and override audio_message() + to_event()
#    (see LiveStreamTransport for a reference).
```

## Conversational-agent demo (example)

`examples/device_agent.py` models the real voice-device
assistant — a natural multi-turn voice agent whose tools (`take_photo`,
`route_directive` a.k.a. describe-scene, `start_live_ai`,
`resolve_contact`/`initiate_call`) drive the hardware. It tests the *policies*
that make such an agent safe, not just whether a tool fired:

- **Confirm-then-act** — the camera must never activate without asking first;
  capture only after explicit consent. (Over the voice wire the agent only
  transmits the *confirmed* `take_photo()` — `intent` isn't sent — so the voice
  suite checks **turn order**: no capture on the first reply. In the text loop,
  where `intent` is observable, it's asserted directly.)
- **Describe-scene guardrail** — casual/ambiguous speech ("देखो", "let me see")
  must NOT trigger `DESCRIBE_77` (camera).
- **Call ordering** — `resolve_contact` before `initiate_call`.
- **Stay conversational** — small-talk fires no hardware tools.

```bash
agentmark run examples/device_agent.py -v    # offline: 5/7 pass, 2 buggy caught
agentmark run examples/device_gemini.py -v   # live: Gemini caller + Gemini judge
```

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Shubham Pawar.
