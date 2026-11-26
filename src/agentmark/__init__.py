"""Agentmark — a developer-friendly SDK for testing voice & chat AI agents.

Phase 1 (this package): the *logic loop* — a persona-driven simulator talks to
the agent's reasoning layer over text, and a shared eval engine (deterministic
assertions + LLM-as-judge) scores the resulting trace. Voice (the *reality
loop*) arrives in Phase 3 and emits the same trace into the same eval engine.
"""

from __future__ import annotations

__version__ = "0.1.0"

# Phase 0 primitives
from .trace import ConversationTrace, Role, ToolCall, ToolResult, Turn
from .adapter import (
    AgentAdapter, AgentReply, CallableAgentAdapter, HTTPAgentAdapter,
    ScriptedAgentAdapter,
)
from .assertions import AssertionResult, Expect, AgentmarkAssertionError, expect

# Config
from .config import Settings, get_settings, load_dotenv

# Phase 1 engine
from .llm import (
    LLM, GeminiBackend, LiteLLMBackend, ScriptedLLM, get_llm, judge_llm,
    simulator_llm,
)
from .simulator import LLMSimulator, Persona, ScriptedSimulator, Simulator
from .judge import Judge, JudgeResult, LLMJudge, ScriptedJudge
from .tools import MockToolServer, Tool, ToolInvocation
from .runner import RunResult, Scenario, ScenarioReport, evaluate, run_scenario

# Phase 4 — scenario auto-generation + self-critique validation
from .generate import (
    AgentSpec, GeneratedScenario, build_checks, generate_scenarios, to_scenario,
    tool_coverage,
)
from .validate import (
    ValidatedRunResult, Verdict, adjudicate_failure, validate_result,
)

# Persistence layer (Phase 5/6 foundation) — durable run history
from .store import (
    RunStore, SQLiteStore, StoredReport, deserialize_report, open_store,
    serialize_report,
)
# Eval over an already-captured trace (no live conversation)
from .runner import evaluate_trace
# Phase 6 — production-call ingestion
from .ingest import (
    IngestResult, call_log_to_trace, ingest_call, ingest_file,
    live_stream_messages_to_trace, to_trace,
)
# Phase 6 — failure clustering
from .cluster import (
    Cluster, ClusterReport, RootCause, Signal, cluster_from_store,
    cluster_reports, failure_signals,
)
# Phase 5 — scale & concurrency (orchestration)
from .orchestrator import (
    BatchResult, ItemResult, ingest_files, run_batch, run_scenarios,
)

# Phase 3 — voice (reality loop). Imported lazily so the dependency-free core
# (`import agentmark`) never pulls numpy/google-cloud unless a voice symbol is used.
_LAZY_VOICE = {
    "AudioBuffer": "audio", "NoiseConfig": "audio", "apply_noise": "audio",
    "resample": "audio",
    "GoogleCloudTTS": "tts", "ScriptedTTS": "tts", "TTS": "tts",
    "VoiceProfile": "tts", "render": "tts",
}


def __getattr__(name: str):  # PEP 562 — lazy attribute access
    module = _LAZY_VOICE.get(name)
    if module:
        import importlib
        return getattr(importlib.import_module(f".{module}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "__version__",
    # trace
    "ConversationTrace", "Role", "ToolCall", "ToolResult", "Turn",
    # adapters
    "AgentAdapter", "AgentReply", "CallableAgentAdapter", "HTTPAgentAdapter",
    "ScriptedAgentAdapter",
    # assertions
    "AssertionResult", "Expect", "AgentmarkAssertionError", "expect",
    # config
    "Settings", "get_settings", "load_dotenv",
    # llm
    "LLM", "GeminiBackend", "LiteLLMBackend", "ScriptedLLM", "get_llm",
    "judge_llm", "simulator_llm",
    # simulator
    "LLMSimulator", "Persona", "ScriptedSimulator", "Simulator",
    # judge
    "Judge", "JudgeResult", "LLMJudge", "ScriptedJudge",
    # tools (Phase 2)
    "MockToolServer", "Tool", "ToolInvocation",
    # runner
    "RunResult", "Scenario", "ScenarioReport", "evaluate", "run_scenario",
    # store (Phase 5/6 persistence)
    "RunStore", "SQLiteStore", "StoredReport", "open_store",
    "serialize_report", "deserialize_report",
    # eval-over-trace + Phase 6 ingestion
    "evaluate_trace", "IngestResult", "ingest_call", "ingest_file", "to_trace",
    "call_log_to_trace", "live_stream_messages_to_trace",
    # Phase 6 failure clustering
    "Signal", "Cluster", "RootCause", "ClusterReport", "failure_signals",
    "cluster_reports", "cluster_from_store",
    # Phase 5 orchestration
    "BatchResult", "ItemResult", "run_batch", "run_scenarios", "ingest_files",
    # generate (Phase 4)
    "AgentSpec", "GeneratedScenario", "build_checks", "generate_scenarios",
    "to_scenario", "tool_coverage",
    # validate (Phase 4 self-critique)
    "ValidatedRunResult", "Verdict", "adjudicate_failure", "validate_result",
    # voice (Phase 3)
    "AudioBuffer", "NoiseConfig", "apply_noise", "resample",
    "GoogleCloudTTS", "ScriptedTTS", "TTS", "VoiceProfile", "render",
]
