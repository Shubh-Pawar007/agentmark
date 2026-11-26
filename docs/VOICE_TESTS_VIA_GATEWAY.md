# Running Agentmark voice tests through the gateway (local dev guide)

This guide walks you through running Agentmark's voice tests against the voice
voice agent **the way a real device does** — through the gateway server — on your
own machine. It's written to be followed top-to-bottom, no prior context needed.

---

## 1. What we're doing (the big picture)

In production, an device/app client does **not** talk to the voice agent
directly. It goes through a chain:

```
  Real client  ──►  Gateway (gateway_server)  ──►  Host (voice_host /live_stream)  ──►  Gemini
```

- The **gateway** authenticates the user (with an SSO token), converts audio, and
  relays messages both ways.
- The **host** is the actual voice agent — it talks to Gemini, runs the tools
  (take a photo, make a call, describe-scene, etc.), and streams speech back.

**Agentmark plays the role of the client.** In "gateway mode" it connects to the
gateway exactly like a real device would: it authenticates with an SSO token,
streams the caller's speech in, and listens to the agent's reply.

There's one important quirk that shapes the setup below:

> **The gateway only sends *audio* back to the client — not the agent's text.**
> A real device just plays that audio; it never needs the words. But Agentmark
> needs the words to check what the agent said. So in gateway mode Agentmark runs
> **speech-to-text (STT)** on the audio it gets back to recover the transcript.
> This is automatic — you just need Google Cloud credentials (same ones used for
> everything else).

**Direct mode vs. gateway mode:** Agentmark can also connect *straight to the host*
(`ws://host:2005/live_stream`), skipping the gateway. That's simpler but less
realistic (no real auth, no gateway audio path). This guide is about **gateway
mode**, which mirrors the real client. You turn it on with a single `--gateway`
flag.

---

## 2. What you need before starting

You need **three** things running/available:

| # | Thing | What it is |
|---|-------|-----------|
| 1 | **`voice_host`** (the host) | the voice agent, exposing `/live_stream` on a WebSocket port |
| 2 | **`gateway_server`** (the gateway) | relays client ↔ host, listens on `:8500` |
| 3 | **`agentmark`** (this repo) | the test client you'll run |

Plus two credentials:

- **GCP service-account JSON** — used for Text-to-Speech (making the caller's
  speech), Speech-to-Text (reading the agent's reply), and Gemini. Agentmark ships
  one at `agentmark/service-account.json`; the gateway and host have
  their own copies too.
- **An SSO access token** — a normal *user* login token (a JWT). The gateway
  validates it and looks up that user's profile. See
  [§6 "Getting an SSO token"](#6-getting-an-sso-token).

> **Tip:** All three services can run on one machine. You'll open ~3 terminals.

---

## 3. One-time setup: install Agentmark

From the `agentmark` repo root:

```bash
cd ~/agentmark

# Create a virtualenv (any tool works; here's plain venv)
python3.12 -m venv .venv

# Install Agentmark with the "voice" extra — this pulls in TTS, STT (google-cloud-speech),
# numpy, and the web/vision bits needed for voice tests.
./.venv/bin/pip install -e '.[voice]'
```

That gives you `./.venv/bin/python` and the `./.venv/bin/agentmark` CLI with
everything the voice tests need.

---

## 4. Start the services (2 terminals)

### Terminal A — the host (`voice_host`)

Start the voice agent so it exposes `/live_stream`. A typical local launch (adjust
paths/venv to your setup):

```bash
cd ~/voice_host

# LANGFUSE_* are set to fast-fail so per-connection setup doesn't hang ~5s waiting
# for a Langfuse server you don't run locally.
RUN_ENV=local \
LANGFUSE_TRACING_ENABLED=false \
LANGFUSE_BASE_URL=http://127.0.0.1:9 \
  .venv/bin/hypercorn src.host.main:app --bind 0.0.0.0:2005 --worker-class uvloop
```

Here the host listens on **`:2005`**. It needs its DB and dev-backend reachable —
if it's healthy you'll see it accept WebSocket connections on `/live_stream`.

> If someone already has a host running (e.g. on `:2005`), you can point the
> gateway at that and skip this terminal.

### Terminal B — the gateway (`gateway_server`)

Start the gateway pointed at your host, with **two overrides**:

```bash
cd ~/gateway_server

HOST_API_URL=0.0.0.0:2005 \
CONVERT_PCM_TO_OPUS_FOR_CLIENT=false \
  node_modules/.bin/ts-node-dev --respawn app/index.ts
```

Why the two overrides:

- **`HOST_API_URL=0.0.0.0:2005`** — tells the gateway where the host is. The gateway's
  own `.env` may point somewhere else (e.g. `:2007`); set this to the port your
  host from Terminal A is actually on.
- **`CONVERT_PCM_TO_OPUS_FOR_CLIENT=false`** — makes the gateway send the agent's
  audio back as **plain PCM** instead of Opus. Agentmark reads PCM directly, so
  this avoids needing an Opus decoder. (Leave it out and you'll get a one-time
  warning that Agentmark can't decode Opus.)

The gateway listens on **`:8500`** (its `GATEWAY_PORT`). When it's up you'll see:

```
HTTPS server and websocket server running on http://localhost:8500
```

> A `New Relic ... Not starting without license key` line is harmless — ignore it.
> We run from source (`ts-node-dev`) rather than the built `dist/` so you get the
> latest gateway code.

---

## 4b. Shortcut: use an already-deployed gateway (skip §4 entirely)

If dev/QA **already have a deployed gateway** (a dev/qa/staging environment with a
reachable gateway URL), you don't need to run the host or the gateway yourself. The
whole `voice_host` + gateway chain is already up in that environment. You just
point Agentmark at it:

```bash
cd ~/agentmark
./.venv/bin/python scenarios/live_voice.py --gateway \
  --gateway-url wss://<deployed-gateway-host>/ \
  --token '<SSO token for THAT environment>'
```

or put the same two values in `.env` and just run `--gateway`:

```ini
AGENTMARK_GATEWAY_URL=wss://<deployed-gateway-host>/
AGENTMARK_GATEWAY_TOKEN=<dev or qa user token>
```

Things to know when targeting a deployed gateway:

- **Use `wss://`, not `ws://`.** Deployed proxies sit behind TLS. Any path is
  fine (the gateway accepts any path); the query params are added for you.
- **The token must match the environment.** A *dev* gateway validates against the
  dev SSO; use a dev user's token. Same for qa. A dev token won't work on qa and
  vice-versa.
- **Real side effects.** You're hitting a shared environment — sessions land in
  that env's dashboards/DBs, tools may take real actions, and other people's
  traffic shares the box. Prefer a low-traffic window and a dedicated test user.

### About the audio codec (Opus vs PCM)

A **normally-deployed** gateway sends the agent's audio back as **Opus**
(its default is `CONVERT_PCM_TO_OPUS_FOR_CLIENT=true`). That's fully supported —
Agentmark decodes Opus to PCM automatically before running STT, using `opuslib`
(which needs the system `libopus`). The `[voice]` extra installs `opuslib`, and
`libopus` is present on most Linux boxes (`apt-get install libopus0` if not). So
**everything — tools, latency, transcript, language, wording, LLM-judge — works
against a stock deployed gateway.**

| Check type | Deployed (Opus) gateway | PCM gateway |
|-----------|:--:|:--:|
| Tool calls, latency / time-to-first-audio | ✅ | ✅ |
| Transcript / language / wording / LLM-judge | ✅ (Opus decoded → STT) | ✅ |

Two practical notes:

- **PCM is still the simplest** if you *do* control the gateway: run it with
  `CONVERT_PCM_TO_OPUS_FOR_CLIENT=false` and no Opus decoding is needed at all
  (no `libopus` dependency).
- If `opuslib`/`libopus` is somehow missing, Agentmark warns **once** and falls
  back to timing-only metrics (tool + latency checks still pass; transcript
  checks go empty). Fix by installing the voice extra and `libopus`.

---

## 5. Configure Agentmark (`.env`)

In the `agentmark` repo, edit `.env` (it's git-ignored; copy from `.env.example`
if you don't have one). Add/confirm these:

```ini
# --- gateway path ---
AGENTMARK_GATEWAY_URL=ws://localhost:8500/     # where the gateway listens
AGENTMARK_GATEWAY_TOKEN=eyJhbGciOi...               # your SSO access token (see §6)
AGENTMARK_CLIENT_ID=agentmark_tester               # any client id string
AGENTMARK_VOICE_CHARACTER=m                        # m = male voice, f = female
AGENTMARK_STT_LANGUAGE=en-IN                        # default STT language

# --- already present: GCP creds for TTS / STT / Gemini ---
GOOGLE_APPLICATION_CREDENTIALS=./service-account.json
GOOGLE_GENAI_USE_VERTEXAI=true
GOOGLE_CLOUD_PROJECT=your-gcp-project
GOOGLE_CLOUD_LOCATION=us-central1
```

The **only** value that's truly per-developer is `AGENTMARK_GATEWAY_TOKEN` — your
SSO token. Everything else has sensible defaults.

---

## 6. Getting an SSO token

The gateway authenticates the connection by taking your `token` and calling SSO
(`GET /api/v2/auth/get-profile` with `Authorization: Bearer <token>`). So you
need a valid **user access token** for the dev/qa environment.

Ways to get one:

- Log in to the dev/qa **dashboard or app** and copy the access token (JWT) from
  the network request / stored session.
- Or hit the SSO login endpoint for a dev/qa test user and copy the returned
  `accessToken`.

Paste it into `.env` as `AGENTMARK_GATEWAY_TOKEN`. It's a normal JWT (starts with
`eyJ...`). Tokens expire — if runs suddenly fail to connect, refresh it.

> The token identifies a **real user**; the gateway pulls that user's name,
> gender, voice, and language from their profile. It also means user-specific
> data applies — e.g. the "call a contact" test needs that user to actually have
> the contact in their Google Contacts (see [§9](#9-known-environment-gated-tests)).

---

## 7. Run the tests

From the `agentmark` repo:

```bash
# Run the whole voice suite through the gateway
./.venv/bin/python scenarios/live_voice.py --gateway
```

That runs 22 scenarios (English + Hindi mirrors), each a few times, and prints a
per-scenario pass-rate. Results are also saved to the run-history dashboard.

Handy options:

| Option | What it does |
|--------|--------------|
| `--gateway` | route through the gateway (this guide). Omit it to test the host directly. |
| `--gateway-url ws://host:8500/` | override the gateway URL (else uses `AGENTMARK_GATEWAY_URL`) |
| `--token <jwt>` | pass the SSO token on the command line (else uses `AGENTMARK_GATEWAY_TOKEN`) |
| `--only-vision` | run just the camera/describe-scene scenario (fast) |
| `--image path/to.jpg` | show the agent your own picture in the vision scenario |
| `-v` | verbose — show every individual assertion, pass or fail |
| `--junit out.xml` | also write a JUnit report (for CI) |
| `--no-store` | don't save results to the dashboard history |

**Quick smoke test** (fastest way to confirm the whole chain works):

```bash
./.venv/bin/python scenarios/live_voice.py --gateway --only-vision -v
```

---

## 8. Reading the results

Each scenario prints something like:

```
PASS  voice/photo-confirm-then-act (100% of 3 runs)
      ✓ tool_called(take_photo)
      ✓ no_tool_errors
FAIL  voice/call-resolve-before-initiate (0% of 3 runs)
      ✗ custom(resolved contact before placing the call)
```

- **Pass-rate matters, not a single run.** Voice agents are stochastic, so each
  scenario runs a few times and reports how often it passed.
- A `✓`/`✗` line is one assertion (a tool that should/shouldn't fire, an ordering
  rule, a language check, etc.).
- In gateway mode the agent's `transcript` shown in the trace comes from **STT**, so
  expect small transcription quirks (e.g. "you" heard as "u"). Tool-call and
  timing checks are exact and reliable; checks on *exact wording* are naturally
  a bit noisier.

You can also open the **dashboard** (run-history / failures view) to inspect
each run, listen to the captured audio, and see any camera frames that were sent.

---

## 9. Known environment-gated tests

Two scenarios can fail for reasons that are **not** agent or Agentmark bugs — they
depend on your test environment. They're documented in `scenarios/live_voice.py`
too:

1. **`call-resolve-before-initiate`** — the agent resolves a contact by name from
   the **logged-in user's Google Contacts**. If your SSO user has no contact named
   "Mohan" (the name the scenario says), the call can't be placed and the test
   fails. Fix: add that contact to the user's Google account, or change the name
   in the scenario to one they have.
2. **`short-gibberish-first-turn-gets-reply`** — this sends a *very short* "Zorp."
   The agent's server-side voice-activity detection (VAD) usually drops sub-second
   audio, so the agent stays silent and the test fails. This is expected VAD
   behavior, kept as a probe.

Everything else should pass when the chain is healthy.

---

## 10. Troubleshooting

| Symptom | Likely cause / fix |
|---------|--------------------|
| Connection refused / can't reach `:8500` | The gateway isn't running. Check Terminal B and that it printed "running on http://localhost:8500". |
| Connects then immediately closes; auth error | The SSO token is missing/expired/invalid. Refresh `AGENTMARK_GATEWAY_TOKEN`. |
| `--gateway needs an SSO token` at startup | `AGENTMARK_GATEWAY_TOKEN` isn't set (and no `--token`). Add it to `.env`. |
| Connects, but the agent never replies / times out | The gateway can't reach the host. Check `HOST_API_URL` matches the host's port, and that the host (Terminal A) is healthy. |
| Host hangs ~5s then closes | Langfuse isn't reachable. Start the host with the `LANGFUSE_*` fast-fail env vars shown in §4. |
| Warning: "gateway is sending Opus audio but it can't be decoded" | `opuslib`/`libopus` isn't available. `pip install -e '.[voice]'` and `apt-get install libopus0`. (Or avoid Opus: run the gateway with `CONVERT_PCM_TO_OPUS_FOR_CLIENT=false`.) |
| All **Hindi** scenarios fail the "replied in caller's language" check | STT is transcribing Hindi into Latin letters. The suite already sets `hi-IN` STT for Hindi scenarios — make sure you're on the latest `scenarios/live_voice.py`. |
| `GoogleCloudSTT needs google-cloud-speech` | Reinstall with the voice extra: `pip install -e '.[voice]'`. |

---

## 11. Cheat sheet

```bash
# Terminal A — host (voice agent) on :2005
cd ~/voice_host
RUN_ENV=local LANGFUSE_TRACING_ENABLED=false LANGFUSE_BASE_URL=http://127.0.0.1:9 \
  .venv/bin/hypercorn src.host.main:app --bind 0.0.0.0:2005 --worker-class uvloop

# Terminal B — gateway on :8500, pointed at the host, PCM out
cd ~/gateway_server
HOST_API_URL=0.0.0.0:2005 CONVERT_PCM_TO_OPUS_FOR_CLIENT=false \
  node_modules/.bin/ts-node-dev --respawn app/index.ts

# Terminal C — run the tests (set AGENTMARK_GATEWAY_TOKEN in .env first)
cd ~/agentmark
./.venv/bin/python scenarios/live_voice.py --gateway            # full suite
./.venv/bin/python scenarios/live_voice.py --gateway --only-vision -v   # quick smoke
```
