# Voice testing in CI — QA template

A copy-paste starting point for running **AI voice agent tests** in a pipeline.

| File | What it is |
|------|-----------|
| `voice_suite.py` | **The file you edit.** Define one `VoiceScenario` per behaviour (caller lines + checks + `runs=N`). |
| `run_voice_ci.py` | CI entrypoint. Runs the suite, prints a report, writes JUnit XML, exits non-zero if any scenario is below its pass-rate gate. |
| `.gitlab-ci.example.yml` | A `voice-tests` job to drop into your project's real `.gitlab-ci.yml`. |

## How it works

You write what the **caller says** (`lines`). Agentmark speaks it via TTS over the
agent's real WebSocket transport, records the reply — transcript, audio, and
timing — into a `ConversationTrace`, then grades it with your `checks` (and an
optional LLM judge). Voice agents are stochastic, so each scenario runs **N
times → a pass-rate**, and the job gates on that rate.

The same assertion API used for text scenarios works on voice traces
(`tool_called`, `tool_call_order`, `agent_does_not_say`, …), plus voice-specific
timing metrics available per run in `agent_turn.meta["voice_metrics"]`:
`response_latency_ms`, `time_to_first_audio_ms`, `max_dead_air_ms`,
`agent_audio_ms`, `interrupted`.

## Run it locally

```bash
pip install -e '.[voice,live]'

# needs Google Cloud creds for TTS (and Vertex AI if you add an LLM judge)
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/sa.json
export GOOGLE_CLOUD_PROJECT=your-gcp-project GOOGLE_GENAI_USE_VERTEXAI=true

# point at your agent
export AGENT_WS_URL=wss://staging-agent.internal/live_stream

python examples/ci/run_voice_ci.py
```

Iterate on scenario design interactively with the Voice Studio UI
(`agentmark voice serve`, http://127.0.0.1:8770) before scripting them here.

## Wire into GitLab

1. Copy the `voice-tests` job from `.gitlab-ci.example.yml` into your project's
   `.gitlab-ci.yml`.
2. Add masked CI variables: `GCP_SA_KEY` (service-account JSON) and
   `AGENT_WS_URL`.
3. Ensure the runner can reach the agent's WebSocket (network / VPN).

GitLab renders the JUnit report per scenario in the merge request, and a
regression (pass-rate below `MIN_PASS_RATE` in `voice_suite.py`) fails the job.

## Non-voice agents

Point `transport_factory` at `GenericWebSocketTransport(url, audio_builder=...,
event_parser=...)` instead of `LiveStreamTransport` — adapts any
JSON-over-WebSocket voice agent (Vapi, Retell, your own) with no subclassing.
See the commented block at the bottom of `voice_suite.py`.
