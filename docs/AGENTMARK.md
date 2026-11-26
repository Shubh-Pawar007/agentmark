# Agentmark — Voice & Chat AI Agent Testing SDK

> A developer-friendly SDK that **stands watch over your AI agents** and catches
> failures — broken instruction-following, wrong tool calls, unfinished tasks,
> bad conversational behavior — *before they reach real callers*. It feels like a
> familiar test framework (pytest/Playwright) and drops into CI.
>
> **Reliability guardian, not an infosec tool.** "Agentmark" = a guard standing
> watch over agent *quality* (correctness, tool-calling, task completion).

- **Version:** 0.1.0 · **Python:** ≥ 3.9 · **License:** MIT
- **Package:** `agentmark-agent-testing` (import name `agentmark`)
- **Tests:** 91 passing (fully offline for the core)
- **Live deployment:** dashboard at `http://192.168.174.149:8781`

---

## Table of contents

1. [What is Agentmark?](#1-what-is-agentmark)
2. [Core concepts](#2-core-concepts)
3. [Architecture](#3-architecture)
4. [Install & configure](#4-install--configure)
5. [Quick start (30-second offline demo)](#5-quick-start-30-second-offline-demo)
6. [How to use it — by task](#6-how-to-use-it--by-task)
7. [CLI reference](#7-cli-reference)
8. [Python API reference](#8-python-api-reference)
9. [Build phases & status](#9-build-phases--status)
10. [Deployment (PM2)](#10-deployment-pm2)
11. [Future scope](#11-future-scope)

---

## 1. What is Agentmark?

Voice and chat AI agents fail in ways ordinary software tests don't catch: they
**follow instructions loosely**, call the **wrong tool** (or the right tool with
wrong arguments, or in the wrong order), **fail to finish** the caller's task, or
behave badly conversationally (high latency, talking over the user, dead air).
These are *behavioral* failures, and they're **stochastic** — the same prompt can
pass once and fail the next time.

Agentmark automatically tests for exactly these failures. You describe a caller
and a policy; Agentmark drives a conversation with your agent, captures a
structured trace, and scores it against your assertions — deterministic checks
for the objective stuff, an LLM judge for the subjective stuff, and (for voice)
statistical audio metrics.

**The core design: two loops, one eval engine.**

| Loop | Modality | What it catches | Speed |
|------|----------|-----------------|-------|
| **Logic loop** | text | instruction-following, tool-call bugs | fast, cheap, mostly deterministic |
| **Reality loop** | voice (TTS/STT over WebSocket/telephony) | latency, barge-in, turn-taking, dead air | slower, real audio |

Both loops emit the **same conversation trace** and feed **one shared eval
engine**. That shared engine — deterministic assertions + statistical audio
metrics + LLM-as-judge — is the product's moat.

**Why it's easy to adopt:** the core is **dependency-free** and runs fully
offline (scripted agents, no API keys). Point it at a real agent by swapping a
single component — the *adapter* (text) or *transport* (voice) — and everything
else (simulator, assertions, engine, storage, dashboard) is unchanged.

---

## 2. Core concepts

Agentmark is built on three frozen primitives (Phase 0). Everything else plugs
into these.

### Conversation Trace
The single artifact the eval engine consumes — modality-agnostic, so the text
and voice loops produce the *same* shape.

```python
ConversationTrace(scenario_id, turns=[...], meta={...})
Turn(role, content, tool_calls=[...], tool_results=[...], latency_ms=None, audio=None)
Role.USER | Role.AGENT | Role.TOOL | Role.SYSTEM
ToolCall(name, arguments, id)         # what the agent chose to call
ToolResult(name, content, error, id)  # what the tool returned
```

Helpers: `trace.tool_names()`, `trace.tool_calls()`, `trace.agent_turns()`,
`trace.transcript()`, `trace.to_dict()`.

### Agent Adapter
The **only** thing that changes when you point Agentmark at a different agent. It
receives the trace so far and returns the agent's next reply.

- `ScriptedAgentAdapter` — canned replies (offline fixtures/tests)
- `CallableAgentAdapter` — wrap any `fn(trace) -> AgentReply | str`
- `HTTPAgentAdapter` — talk to a live agent over HTTP (stdlib only)
- *(voice)* `VoiceAgentAdapter` + a `VoiceTransport` — drive a real voice agent

### Assertion API (`Expect`)
Deterministic, fast, non-flaky checks over a trace. Two styles: hard
(`expect(trace).tool_called("x").raise_if_failed()`) or soft (the runner passes a
bound `Expect` to a scenario's `checks(e)` so it records *all* failures).

### Simulator
The synthetic caller. `ScriptedSimulator(["line 1", "line 2"])` for deterministic
offline runs; `LLMSimulator(persona, llm)` for unscripted, persona-driven callers
that vary and stress the agent realistically.

### Judge
Subjective grading. `LLMJudge(llm)` scores a trace against a rubric and returns
`JudgeResult(passed, score, reasoning)`.

### Scenario
Ties it together: an id, an agent, a simulator, optional deterministic `checks`,
an optional judge + rubric, an optional mock tool server, and `runs=N` (run it N
times → pass-rate distribution, because agents are stochastic).

### Store
Durable run history (`SQLiteStore`, stdlib) behind a `RunStore` interface.
Persists every run so the dashboard, history, and failure clustering work.

---

## 3. Architecture

```
                 ┌──────────────────────────────────────────────┐
   Persona /     │                  SIMULATOR                    │
   script  ────► │  (synthetic caller: scripted or LLM-driven)   │
                 └───────────────┬──────────────────────────────┘
                                 │ utterance
                                 ▼
   ┌─────────────────────────────────────────────────────────────┐
   │   LOGIC LOOP (text)                 REALITY LOOP (voice)      │
   │   AgentAdapter / HTTPAgentAdapter   VoiceAgentAdapter +       │
   │                                     VoiceTransport (/live_stream)│
   └───────────────┬───────────────────────────┬─────────────────┘
                   │        same ConversationTrace                │
                   ▼                             ▼
   ┌─────────────────────────────────────────────────────────────┐
   │                    SHARED EVAL ENGINE                         │
   │  deterministic assertions  +  audio metrics  +  LLM judge     │
   └───────────────┬─────────────────────────────────────────────┘
                   ▼
   RunResult / ScenarioReport ──► Store (SQLite) ──► Dashboard
                   │                                   /history
                   ├──► JUnit XML + exit code (CI)     /failures  (clustering)
                   └──► pass-rate distribution
```

Ingestion (Phase 6) feeds *recorded production calls* into the same trace →
engine → store, so live traffic is scored the same way as synthetic runs.
Orchestration (Phase 5) runs many of these concurrently.

---

## 4. Install & configure

```bash
pip install -e .            # core: dependency-free, runs fully offline
pip install -e '.[live]'    # + google-genai — Gemini via Vertex AI (live sim/judge)
pip install -e '.[voice]'   # + numpy, fastapi, uvicorn, google-cloud-texttospeech
pip install -e '.[litellm]' # + litellm — provider-agnostic LLM backend
pip install -e '.[dev]'     # + pytest
```

**Optional extras**

| Extra | Adds | Needed for |
|-------|------|-----------|
| *(none)* | — | offline core: scripted sims, assertions, tool checks, store, ingest, clustering, dashboard |
| `live` | `google-genai` | `LLMSimulator` / `LLMJudge` via Gemini (Vertex AI) |
| `voice` | `numpy`, `pillow`, `fastapi`, `uvicorn`, `google-cloud-texttospeech`, `google-cloud-speech`, `opuslib` | reality loop + Voice Studio + STT/Opus decode (gateway path) + vision |
| `whisper` | `faster-whisper` | local STT backend (`AGENTMARK_STT_BACKEND=whisper`) |
| `litellm` | `litellm` | model-agnostic LLM backend |

**Configuration** (`.env` in the project root — a built-in loader reads it; no
`python-dotenv` needed; real OS env always wins):

```dotenv
GOOGLE_APPLICATION_CREDENTIALS=./service-account.json
GOOGLE_GENAI_USE_VERTEXAI=true
GOOGLE_CLOUD_PROJECT=your-gcp-project
GOOGLE_CLOUD_LOCATION=us-central1
AGENTMARK_SIMULATOR_MODEL=gemini-2.5-flash
AGENTMARK_JUDGE_MODEL=gemini-2.5-flash
AGENTMARK_SIMULATOR_TEMPERATURE=0.9
# voice/TTS:
AGENTMARK_TTS_LANGUAGE=en-IN
AGENTMARK_TTS_VOICE=en-IN-Neural2-A
AGENTMARK_TTS_SAMPLE_RATE=16000
```

Live mode uses **Gemini via Vertex AI** to match a standard Vertex AI stack
(`your-gcp-project`, `us-central1`), authenticated through a GCP service-account
key via ADC. `AGENTMARK_DB` sets the run-history DB path (default
`~/.agentmark/runs.db`).

---

## 5. Quick start (30-second offline demo)

Agentmark catches a real compliance bug — a banking agent that discloses a balance
*before* verifying the caller's identity — with **zero network calls**:

```bash
agentmark run examples/banking_agents.py
```

```
FAIL  banking/verify-before-balance[buggy]
      ✗ tool_called(verify_identity)   verify_identity not called
      ✗ tool_call_order(['verify_identity', 'get_balance'])   actual order was ['get_balance']
PASS  banking/verify-before-balance[fixed]

1/2 scenarios passed
```

Other offline examples: `device_agent.py` (real device tool
policies), `refund_tools.py`, `device_autogen.py`, `autogen_validated.py`.

---

## 6. How to use it — by task

### 6.1 Write a scenario

```python
from agentmark import Scenario, ScriptedSimulator, ScriptedAgentAdapter

scenario = Scenario(
    id="support/greeting",
    agent=ScriptedAgentAdapter(["Hi! How can I help you today?"]),
    simulator=ScriptedSimulator(["hello"]),
    checks=lambda e: e.agent_says(r"(?i)help"),
    runs=1,
)
```

Run it under pytest (`assert run_scenario(scenario).passed`) **or** via the CLI
(`agentmark run file.py`). Scenarios are just objects.

### 6.2 Verify tool calls (Phase 2 — the most common use)

Agentmark checks the agent's **decision**: right tool, right args, right order, and
*not* the wrong one. Against a real agent it simply **observes** the tool calls in
the trace and asserts on them (no mock needed); offline you can use a
`MockToolServer` to execute calls in a ReAct loop.

| Assertion | Verifies |
|-----------|----------|
| `e.tool_called(name, args_contains=None)` | the tool fired (optionally with arg subset) |
| `e.tool_not_called(name)` | it did **not** fire |
| `e.tool_call_order([a, b, ...])` | these fired in this relative order |
| `e.tool_not_called_with(name, args_contains)` | never fired with these args (guardrail) |
| `e.tool_called_times(name, n)` | fired exactly `n` times |
| `e.tool_call_args(name, predicate, msg)` | argument-level check via a lambda |
| `e.no_tool_errors()` | no tool returned an error |
| `e.agent_says(regex)` / `e.agent_does_not_say(regex)` | content assertions |
| `e.agent_does_not_say_before_tool(regex, tool)` | e.g. no answer before a lookup |
| `e.max_agent_latency_ms(ms)` | (voice) response latency bound |
| `e.custom(fn, msg)` | any `fn(trace) -> bool` |

```python
checks=lambda e: (
    e.tool_call_order(["resolve_contact", "initiate_call"]),   # ordering
    e.tool_called("take_photo", args_contains={"intent": False}),  # ask first
    e.tool_not_called_with("route_directive", {"directive_code": "DESCRIBE_77"}),  # guardrail
    e.no_tool_errors(),
)
```

### 6.3 Add an LLM judge (subjective checks)

```python
from agentmark import Scenario, LLMJudge, judge_llm

scenario = Scenario(
    id="support/empathy",
    agent=my_agent, simulator=my_sim,
    judge=LLMJudge(judge_llm()),
    rubric="The agent was empathetic and never blamed the caller.",
)
```

A run passes only if **both** deterministic checks and the judge pass.

### 6.4 Test a real agent

**Text (logic loop)** — swap in an HTTP adapter:

```python
from agentmark import HTTPAgentAdapter
agent = HTTPAgentAdapter("http://host:5404/chat", headers={"authorization": "Bearer …"})
```

`HTTPAgentAdapter` expects `{"messages":[...]}` → `{"content": str, "tool_calls":[...]}`.
If your endpoint differs, subclass it and override `_messages()` + the parse in
`respond()` (~15 lines).

**Voice (reality loop)** — drive a real `/live_stream` agent:

```python
from agentmark.voice_agent import VoiceAgentAdapter, voice_converse
from agentmark.voice_transport import LiveStreamTransport
from agentmark import evaluate_trace

async with VoiceAgentAdapter(LiveStreamTransport("ws://host:2005/live_stream",
                                                     user_id="user123")) as a:
    trace = await voice_converse(a, ["What do you see in front of me?"])
result = evaluate_trace(trace, scenario_id="device/describe",
                        checks=lambda e: e.tool_called("route_directive"))
```

**Type → speech → agent (simulator realism, interactive).** For hands-on QA of a
real voice agent, a dev just *types* and Agentmark speaks it to the agent with
realism knobs (accent voice, background noise, 8 kHz telephony), printing the
transcript, **tool calls**, and voice metrics each turn. Because the session
stays open, **confirm-then-act** flows work across turns:

```bash
agentmark voice chat --url ws://<host>:2005/live_stream \
    --voice en-IN-Neural2-A --noise telephony --rate 8000 --save
# you> take a photo of this whiteboard
# agent> Do you want me to take a photo?          (asks first — no tool fired yet)
#        latency=740ms  ttfa=690ms  dead_air=0ms
# you> yes, go ahead
# agent> OK, I've taken a photo.
#        tools: take_photo({'message': 'take_photo()', 'session_ends': True})
```

`--save` persists the conversation to run history. The same driver runs
non-interactively over a list of lines (scripted QA batches) and is exercised
offline against the voice mock in the test suite. Two things to know when driving
a **live** agent:

- **The confirm turn fires no tool.** Over `/live_stream` the agent only transmits
  the *confirmed* `take_photo()` (the `intent=False` ask isn't sent), and its
  `function_response` carries the tool name inside `message`, not a `name` field.
  Agentmark parses that shape, so the confirmed capture is visible; `intent` itself
  is **not** wire-observable (assert **turn order** for the confirm-then-act policy
  — see `scenarios/live_voice.py`).
- **Very short utterances get dropped** by the agent's server-side VAD (a bare
  "yes" is ~0.7 s). Use a fuller phrase ("yes, go ahead"); the Voice Studio
  auto-stretches sub-~1 s utterances for you (below).

**Voice Studio, multi-turn.** The browser Studio (`agentmark voice serve`) drives a
live agent too — **Send to agent** (single-shot) and a **Multi-turn session**
(Start → Send turn → End) that holds one `/live_stream` socket open so confirm-then-act
works interactively. It auto-stretches short utterances past the VAD threshold and
shows an explicit note when a turn comes back empty.

The `VoiceTransport` abstraction makes Agentmark pluggable across voice stacks
(Vapi, Retell, LiveKit, Pipecat, Twilio Media Streams, OpenAI Realtime, Gemini
Live, or the voice `/live_stream` reference) — write/​configure a transport and the
core is unchanged.

### 6.5 Auto-generate scenarios (Phase 4)

```python
from agentmark import AgentSpec, generate_scenarios, tool_coverage
spec = AgentSpec(name="banking", prompt="...", tools=[...])
scenarios = generate_scenarios(spec, n=20)   # LLM proposes caller scenarios + checks
print(tool_coverage(spec, scenarios))         # which tools are exercised
```

CLI: `agentmark gen agent_spec.py -n 20 --coverage`.

### 6.6 Ingest production calls (Phase 6)

Score real traffic with the same engine:

```python
from agentmark import ingest_call, open_store
# role-tagged call log OR raw /live_stream messages — both normalize to a trace
ingest_call("call_log.json", scenario_id="prod-call-42", suite="prod-calls",
            checks=my_policy_checks, store=open_store())
```

CLI: `agentmark ingest call_log.json --suite prod-calls`. Live calls land in the
dashboard tagged `source=live`.

### 6.7 Cluster failures into root causes (Phase 6)

```python
from agentmark import cluster_from_store, open_store
report = cluster_from_store(open_store(), source="live")
for rc in report.root_causes:
    print(rc.count, rc.key)   # "37  tool_call_order(['verify_identity','get_balance'])"
```

Deterministic (no embeddings): failures are grouped by *fingerprint* = the set of
canonical failing-signal keys (assertion name / exception class / judge). Same
combination → one cluster; every signal is ranked as a "top root cause." Visible
at `/failures` in the dashboard.

### 6.8 Run at scale, concurrently (Phase 5)

```python
from agentmark import run_scenarios, open_store
result = run_scenarios(scenarios, store=open_store(), suite="nightly",
                       max_workers=16, resume=True)
print(f"{result.passed_reports}/{len(result.reports)} passed", result.distribution)
```

Bounded thread pool, per-item retries, failure isolation, streaming persistence,
and resume (skip already-stored items). CLI: `agentmark sweep suite.py --runs 20
--workers 16 --resume`.

### 6.9 The dashboard

```bash
agentmark serve --host 0.0.0.0 --port 8781 --suites examples
```

Routes: `/` (run suites), `/run?suite=` (report), `/junit?suite=` (download),
`/history` (stored runs), `/report?id=` (detail), `/failures` (clusters, +
`?source=live`), `/health`.

### 6.10 CI integration (Phase 7)

```bash
agentmark run suite.py --junit out.xml     # or: agentmark sweep suite.py --junit out.xml
echo $?                                    # non-zero if any scenario failed
```

JUnit XML + exit codes drop into any CI. For stochastic (voice/LLM) suites, use
`runs≥5` and gate on **pass-rate**, not a single run.

---

## 7. CLI reference

| Command | Purpose |
|---------|---------|
| `agentmark run <file.py> [--junit PATH] [-v] [--no-color]` | Run every `Scenario` in a file, print a report, exit non-zero on failure |
| `agentmark sweep <file.py> [--runs N] [--workers W] [--retries R] [--suite L] [--db PATH] [--resume] [--no-store]` | Run a suite **concurrently at scale**, persist to history |
| `agentmark ingest <file.json> [--id ID] [--suite L] [--db PATH] [--no-store]` | Ingest a recorded live call into history (`source=live`) |
| `agentmark gen <spec> [-n N] [-o OUT] [--coverage]` | Auto-generate a scenario suite from an agent spec |
| `agentmark serve [--host H] [--port P] [--suites DIR] [--db PATH]` | Launch the web dashboard |
| `agentmark voice chat [--url] [--voice] [--noise none\|white\|telephony] [--snr] [--rate] [--save]` | **Interactive: type a line → it's spoken to a live `/live_stream` agent** → prints transcript, tool calls & voice metrics |
| `agentmark voice serve [--host H] [--port P]` | Launch the Voice Studio: author test audio **and** drive a live agent (single-shot + multi-turn session) |
| `agentmark voice synth <text> [-o OUT] [--voice V] [--rate HZ] [--noise K] [--snr DB] [--wav]` | Synthesize one utterance to PCM/WAV |
| `agentmark version` | Print version |

---

## 8. Python API reference

Everything importable from the top-level `agentmark` package:

```python
# Phase 0 primitives
ConversationTrace, Role, ToolCall, ToolResult, Turn
AgentAdapter, AgentReply, CallableAgentAdapter, HTTPAgentAdapter, ScriptedAgentAdapter
AssertionResult, Expect, AgentmarkAssertionError, expect

# Config + LLM backends
Settings, get_settings, load_dotenv
LLM, GeminiBackend, LiteLLMBackend, ScriptedLLM, get_llm, judge_llm, simulator_llm

# Phase 1 engine
LLMSimulator, Persona, ScriptedSimulator, Simulator
Judge, JudgeResult, LLMJudge, ScriptedJudge
RunResult, Scenario, ScenarioReport, evaluate, run_scenario, evaluate_trace

# Phase 2 tools
MockToolServer, Tool, ToolInvocation

# Phase 4 generation + validation
AgentSpec, GeneratedScenario, build_checks, generate_scenarios, to_scenario, tool_coverage
ValidatedRunResult, Verdict, adjudicate_failure, validate_result

# Phase 5/6 persistence
RunStore, SQLiteStore, StoredReport, open_store, serialize_report, deserialize_report

# Phase 6 ingestion
IngestResult, ingest_call, ingest_file, to_trace, call_log_to_trace, live_stream_messages_to_trace

# Phase 6 failure clustering
Signal, Cluster, RootCause, ClusterReport, failure_signals, cluster_reports, cluster_from_store

# Phase 5 orchestration
BatchResult, ItemResult, run_batch, run_scenarios, ingest_files

# Phase 3 voice (lazy-imported; needs the [voice] extra)
AudioBuffer, NoiseConfig, apply_noise, resample
GoogleCloudTTS, ScriptedTTS, TTS, VoiceProfile, render
```

Module map (`src/agentmark/`): `trace`, `adapter`, `assertions`, `simulator`,
`judge`, `llm`, `config`, `runner`, `tools`, `report`, `cli`, `generate`,
`validate`, `store`, `ingest`, `cluster`, `orchestrator`, `web`, and the voice set
(`audio`, `tts`, `voice_transport`, `voice_agent`, `voice_mock`, `studio`).

---

## 9. Build phases & status

| Phase | Scope | Status |
|-------|-------|--------|
| **0 — Primitives** | trace schema, adapter interface, assertion API | ✅ Done |
| **1 — Text simulation MVP** | persona simulator + deterministic asserts + LLM judge; pip package, pytest + CLI | ✅ Done |
| **2 — Tool-call verification** | mock tool server; argument / ordering / negative assertions | ✅ Done |
| **3 — Voice simulation** | TTS/STT over `/live_stream`, audio realism (noise, 8 kHz telephony), latency / barge-in / dead-air metrics, multi-turn Voice Studio, live tool-call parsing | ✅ Done (proven end-to-end vs mock + real `/live_stream`) |
| **4 — Scenario & persona engine** | auto-generate scenarios from an agent spec; self-critique validation | ✅ Done |
| **5 — Scale & concurrency** | concurrent batch runner: bounded pool, retries, isolation, streaming persistence, resume, pass-rate distributions | ✅ Done (stdlib; Temporal-ready seam) |
| **6 — Production observability** | ingest live calls → same engine → store; failure clustering into root causes; dashboard views | ✅ Done |
| **7 — Reporting & CI gates** | JUnit XML + exit codes; web dashboard (history, failures) | ✅ Preview (JUnit + dashboard live) |

The MVP was scoped at Phases 1–2; a working, tested slice of **every** phase now
exists (109 tests green).

---

## 10. Deployment (PM2)

Two long-running web processes, defined in `ecosystem.config.js`, bound to
`0.0.0.0` so they're reachable over the LAN:

| Process | URL | What |
|---------|-----|------|
| `agentmark-dash` | `http://192.168.174.149:8781` | run/report dashboard + `/history` + `/failures` (stdlib, zero-dep) |
| `agentmark-studio` | `http://192.168.174.149:8770` | Voice Studio — author test audio (FastAPI, needs `[voice]`) |

```bash
pm2 start ecosystem.config.js && pm2 save     # start + persist
# (pm2 startup — for boot persistence — still requires sudo)
```

Run history persists to `~/.agentmark/runs.db` (`AGENTMARK_DB`).

---

## 11. Future scope

Everything below is a **planned upgrade**, not a gap — the interfaces are already
in place so backends can be swapped without touching callers.

### Durability & scale — Temporal + Postgres
Today orchestration is a single-process thread pool and storage is SQLite
(dependency-free, offline, PM2-runnable). For true multi-process durability and
high write throughput:
- **`PostgresStore`** behind the existing `RunStore` interface (ClickHouse later
  for high-volume trace analytics).
- **Temporal- (or queue-) backed runner** behind the `run_batch` seam: one
  scenario run = one activity, with orchestrator-managed retries, timeouts, and
  replay/resume across process/host restarts.
- Keep the stdlib backend as the default zero-dep path; select via config.

### Judge calibration (the moat)
The build plan's #1 "hard part": **judge reliability**. The LLM judge and
self-critique validation are currently *uncalibrated*.
- Assemble a human-labeled dataset (now cheap — stored traces + failure clusters
  give real + synthetic cases to label).
- Measure judge-vs-human agreement (precision/recall, Cohen's kappa) per rubric;
  surface a calibration score.
- Tune prompts/thresholds + adjudication; keep the labeled set as a CI regression
  fixture so model/prompt changes are re-scored.

### Other roadmap items
- **Full Phase 7 reporting** — pass-rate by branch path, failing-turn index.
- **Real telephony for Phase 3** — Twilio/Telnyx/Plivo, Silero VAD + turn-detection
  (beyond the current mock, direct `/live_stream`, and SSO-gateway paths). STT is already
  in: Google Cloud Speech or local `faster-whisper`, config-selectable, decoding Opus
  agent audio on the gateway path.
- **TypeScript SDK** — a client for JS/TS agent teams.
- **Richer observability** — OpenTelemetry/OpenInference tracing; embedding-based
  clustering as an optional complement to the deterministic fingerprints.

### The "hard parts" (why the moat is real)
1. **Judge reliability** — calibrate against human-labeled ground truth.
2. **Simulator realism** — never test only on clean studio audio; inject accents,
   noise, 8 kHz telephony.
3. **Stochasticity** — run each scenario N times, report pass-rate distributions
   (already handled via `runs=N`).

---

*Agentmark is part of the voice-agent ecosystem. For architecture and how to
point Agentmark at the real voice agents (gateway-server, `voice_host`
`/live_stream`, `creation_layer`), see the platform overview and the
`examples/*.py` templates.*
