"""Phase 5 orchestration tests — concurrency, retries, isolation, persistence, resume."""

from __future__ import annotations

import os
import threading
import time

from agentmark.adapter import ScriptedAgentAdapter
from agentmark.orchestrator import ItemResult, run_batch, run_scenarios
from agentmark.runner import RunResult, Scenario, ScenarioReport
from agentmark.simulator import ScriptedSimulator
from agentmark.store import SQLiteStore
from agentmark.trace import ConversationTrace


def _report(key, passed=True, runs=1):
    return ScenarioReport(key, [
        RunResult(key, ConversationTrace(scenario_id=key), passed=passed)
        for _ in range(runs)])


def test_runs_all_items_and_aggregates():
    items = [f"s{i}" for i in range(10)]
    res = run_batch(items, worker=lambda k: _report(k, passed=(int(k[1:]) % 2 == 0)),
                    key_fn=lambda k: k)
    assert res.total == 10
    assert res.errored == 0
    assert res.passed_reports == 5 and res.failed_reports == 5
    assert abs(res.pass_rate - 0.5) < 1e-9
    assert set(i.key for i in res.items) == set(items)


def test_concurrency_is_parallel():
    # 8 items each sleeping 100ms finish far faster than 800ms serial.
    def slow(k):
        time.sleep(0.1)
        return _report(k)
    t0 = time.monotonic()
    res = run_batch([f"s{i}" for i in range(8)], worker=slow, key_fn=lambda k: k,
                    max_workers=8)
    elapsed = time.monotonic() - t0
    assert res.total == 8
    assert elapsed < 0.5            # would be ~0.8s if serial


def test_max_workers_bounds_concurrency():
    active = {"n": 0, "peak": 0}
    lock = threading.Lock()

    def tracked(k):
        with lock:
            active["n"] += 1
            active["peak"] = max(active["peak"], active["n"])
        time.sleep(0.02)
        with lock:
            active["n"] -= 1
        return _report(k)

    run_batch([f"s{i}" for i in range(20)], worker=tracked, key_fn=lambda k: k,
              max_workers=3)
    assert active["peak"] <= 3


def test_retry_then_succeed():
    calls = {"n": 0}

    def flaky(k):
        calls["n"] += 1
        if calls["n"] < 2:
            raise RuntimeError("transient")
        return _report(k)

    res = run_batch(["s0"], worker=flaky, key_fn=lambda k: k, max_retries=2)
    assert res.items[0].ok is True
    assert res.items[0].attempts == 2


def test_failure_isolation_produces_errored_report():
    def worker(k):
        if k == "bad":
            raise ValueError("boom")
        return _report(k)

    res = run_batch(["ok1", "bad", "ok2"], worker=worker, key_fn=lambda k: k,
                    max_retries=1)
    assert res.total == 3
    assert res.errored == 1
    bad = next(i for i in res.items if i.key == "bad")
    assert bad.ok is False
    assert "ValueError" in bad.error
    # the errored item still yields a (failed) report → clusterable
    assert bad.report is not None and bad.report.passed is False
    assert bad.report.runs[0].error and "boom" in bad.report.runs[0].error


def test_streaming_persistence_shares_one_batch(tmp_path):
    store = SQLiteStore(os.path.join(tmp_path, "runs.db"))
    res = run_batch([f"s{i}" for i in range(6)], worker=lambda k: _report(k),
                    key_fn=lambda k: k, store=store, suite="sweepA")
    assert all(i.stored for i in res.items)
    stored = store.list_reports(suite="sweepA", limit=100)
    assert len(stored) == 6
    assert {s.batch_id for s in stored} == {res.batch_id}   # one shared batch


def test_resume_skips_already_stored(tmp_path):
    store = SQLiteStore(os.path.join(tmp_path, "runs.db"))
    run_batch(["a", "b"], worker=lambda k: _report(k), key_fn=lambda k: k,
              store=store, suite="sw")

    seen = []
    res2 = run_batch(["a", "b", "c", "d"], worker=lambda k: (seen.append(k) or _report(k)),
                     key_fn=lambda k: k, store=store, suite="sw", resume=True)
    assert res2.skipped == 2                 # a, b already present
    assert sorted(seen) == ["c", "d"]        # only the new ones ran
    assert res2.total == 2


def test_distribution_over_multiple_runs():
    # each scenario runs 4 times with a mixed pass/fail → pass_rate distribution
    def worker(k):
        n = int(k[1:])
        return ScenarioReport(k, [
            RunResult(k, ConversationTrace(), passed=(i < n))
            for i in range(4)])
    res = run_batch(["s1", "s3"], worker=worker, key_fn=lambda k: k)
    assert res.total_runs == 8
    assert sorted(res.distribution) == [0.25, 0.75]


# --- end-to-end: real scenarios through the eval engine -------------------- #
def _scenario(sid, order_ok):
    # agent either follows a scripted good/short exchange or not; the check is a
    # simple content assertion so we don't need any tools/LLM.
    replies = ["Hello, how can I assist?"] if order_ok else ["Sorry, goodbye."]
    return Scenario(
        id=sid,
        agent=ScriptedAgentAdapter(replies),
        simulator=ScriptedSimulator(["hi"]),
        checks=lambda e: _assert_said(e, "assist"),
        runs=1,
    )


def _assert_said(e, needle):
    said = any(needle in t.content for t in e.trace.agent_turns())
    e._record(f"said({needle})", said, "" if said else f"never said {needle!r}")


def test_run_scenarios_end_to_end(tmp_path):
    store = SQLiteStore(os.path.join(tmp_path, "runs.db"))
    scenarios = [_scenario("good", True), _scenario("bad", False)]
    res = run_scenarios(scenarios, store=store, suite="e2e")
    assert res.total == 2
    by = {i.key: i for i in res.items}
    assert by["good"].report.passed is True
    assert by["bad"].report.passed is False
    assert store.list_reports(suite="e2e", limit=10)   # persisted
