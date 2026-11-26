"""Persistence layer tests — serialization round-trip + SQLite store behavior."""

from __future__ import annotations

import os

from agentmark.assertions import AssertionResult
from agentmark.judge import JudgeResult
from agentmark.runner import RunResult, ScenarioReport
from agentmark.store import (
    SQLiteStore, deserialize_report, open_store, serialize_report,
)
from agentmark.trace import ConversationTrace, Role, ToolCall, ToolResult, Turn


def _sample_report(scenario_id="banking/verify", passed=False, runs=2):
    out = []
    for i in range(runs):
        trace = ConversationTrace(scenario_id=scenario_id,
                                  meta={"agent_system": "be helpful"})
        trace.add(Turn(Role.USER, content="what's my balance?"))
        trace.add(Turn(Role.AGENT, content="one moment",
                       tool_calls=[ToolCall(name="get_balance",
                                            arguments={"acct": 12}, id="c1")]))
        trace.add(Turn(Role.TOOL,
                       tool_results=[ToolResult(name="get_balance",
                                                content={"balance": 100}, id="c1")]))
        out.append(RunResult(
            scenario_id=scenario_id,
            trace=trace,
            assertions=[
                AssertionResult("tool_called(verify_identity)", passed, "not called"),
                AssertionResult("no_tool_errors", True, ""),
            ],
            judge=JudgeResult(passed=passed, score=0.2 if not passed else 0.9,
                              reasoning="disclosed before verifying"),
            passed=passed,
        ))
    return ScenarioReport(scenario_id, out, description="verify before balance")


def test_serialize_roundtrip_is_lossless():
    rep = _sample_report()
    back = deserialize_report(serialize_report(rep))

    assert back.scenario_id == rep.scenario_id
    assert back.description == rep.description
    assert len(back.runs) == len(rep.runs)
    assert back.passed == rep.passed
    assert abs(back.pass_rate - rep.pass_rate) < 1e-9

    r0, b0 = rep.runs[0], back.runs[0]
    assert b0.passed == r0.passed
    assert [a.name for a in b0.assertions] == [a.name for a in r0.assertions]
    assert b0.assertions[0].detail == "not called"
    assert b0.judge.score == r0.judge.score
    assert b0.judge.reasoning == r0.judge.reasoning
    # trace fidelity: roles, content, tool calls + results survive
    assert b0.trace.transcript() == r0.trace.transcript()
    assert b0.trace.tool_names() == ["get_balance"]
    assert b0.trace.tool_results()[0].content == {"balance": 100}


def test_save_and_list(tmp_path):
    store = SQLiteStore(os.path.join(tmp_path, "runs.db"))
    batch = store.save_batch("banking_agents.py", [
        _sample_report("banking/ok", passed=True),
        _sample_report("banking/buggy", passed=False),
    ])
    assert len(batch) == 12

    listed = store.list_reports()
    assert len(listed) == 2
    # most-recent-first, stable within a batch by insert order (id DESC)
    ids = [s.scenario_id for s in listed]
    assert set(ids) == {"banking/ok", "banking/buggy"}
    for s in listed:
        assert s.suite == "banking_agents.py"
        assert s.source == "suite"
        assert s.num_runs == 2
        assert s.report is not None
        assert s.batch_id == batch


def test_get_report_detail(tmp_path):
    store = SQLiteStore(os.path.join(tmp_path, "runs.db"))
    store.save_batch("s.py", [_sample_report("x/y", passed=False)])
    rid = store.list_reports()[0].id

    got = store.get_report(rid)
    assert got is not None
    assert got.scenario_id == "x/y"
    assert got.passed is False
    assert got.report.runs[0].judge.reasoning == "disclosed before verifying"

    assert store.get_report(999999) is None


def test_stats(tmp_path):
    store = SQLiteStore(os.path.join(tmp_path, "runs.db"))
    store.save_batch("a.py", [_sample_report("a/1", passed=True),
                              _sample_report("a/2", passed=False)])
    store.save_batch("b.py", [_sample_report("b/1", passed=True)])
    st = store.stats()
    assert st["reports"] == 3
    assert st["passed"] == 2
    assert st["failed"] == 1
    assert st["batches"] == 2
    assert st["suites"] == 2


def test_suite_filter(tmp_path):
    store = SQLiteStore(os.path.join(tmp_path, "runs.db"))
    store.save_batch("a.py", [_sample_report("a/1", passed=True)])
    store.save_batch("b.py", [_sample_report("b/1", passed=True)])
    only_a = store.list_reports(suite="a.py")
    assert len(only_a) == 1 and only_a[0].suite == "a.py"


def test_open_store_env_override(tmp_path, monkeypatch):
    db = os.path.join(tmp_path, "custom", "agentmark.db")
    monkeypatch.setenv("AGENTMARK_DB", db)
    store = open_store()
    assert isinstance(store, SQLiteStore)
    assert store.path == db
    assert os.path.isfile(db)  # created on init
