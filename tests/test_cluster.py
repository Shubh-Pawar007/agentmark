"""Phase 6 failure-clustering tests."""

from __future__ import annotations

import os

from agentmark.assertions import AssertionResult
from agentmark.cluster import (
    cluster_from_store, cluster_reports, failure_signals,
)
from agentmark.judge import JudgeResult
from agentmark.runner import RunResult, ScenarioReport
from agentmark.store import SQLiteStore, StoredReport
from agentmark.trace import ConversationTrace


def _stored(rid, scenario_id, suite, source, passed, *, assertions=None,
            error=None, judge_fail=False):
    trace = ConversationTrace(scenario_id=scenario_id)
    run = RunResult(
        scenario_id=scenario_id, trace=trace,
        assertions=assertions or [], error=error,
        judge=JudgeResult(passed=not judge_fail, score=0.1, reasoning="bad")
        if judge_fail else None,
        passed=passed,
    )
    report = ScenarioReport(scenario_id, [run])
    return StoredReport(rid, "batch", suite, scenario_id, source, passed,
                        0.0 if not passed else 1.0, 1, "2026-07-29T04:00:00", report)


def _fail_order():
    return [AssertionResult("tool_call_order(['verify_identity', 'get_balance'])",
                            False, "actual order was ['get_balance']"),
            AssertionResult("no_tool_errors", True, "")]


def test_failure_signals_extracts_kinds():
    run = RunResult("x", ConversationTrace(),
                    assertions=_fail_order(),
                    error=None, judge=None, passed=False)
    sigs = failure_signals(run)
    assert len(sigs) == 1                      # only the failing assertion
    assert sigs[0].kind == "tool_call_order"
    assert sigs[0].key.startswith("tool_call_order(")


def test_identical_failures_cluster_together():
    stored = [
        _stored(1, "bank/call-a", "prod", "live", False, assertions=_fail_order()),
        _stored(2, "bank/call-b", "prod", "live", False, assertions=_fail_order()),
        _stored(3, "bank/call-c", "prod", "live", False, assertions=_fail_order()),
    ]
    rep = cluster_reports(stored)
    assert rep.total_failures == 3
    assert rep.num_clusters == 1
    cl = rep.clusters[0]
    assert cl.count == 3
    assert cl.representative.report_id == 1
    assert "tool_call_order" in cl.kinds


def test_different_failures_split_and_rank():
    order = _fail_order()
    missing = [AssertionResult("tool_called(verify_identity)", False, "not called")]
    stored = [
        _stored(1, "s1", "prod", "live", False, assertions=order),
        _stored(2, "s2", "prod", "live", False, assertions=order),
        _stored(3, "s3", "prod", "live", False, assertions=missing),
        _stored(4, "s4", "sim", "suite", False, error="TimeoutError('no reply')"),
        _stored(5, "s5", "sim", "suite", True, assertions=[]),   # passed → ignored
    ]
    rep = cluster_reports(stored)
    assert rep.total_failures == 4                # the passed one excluded
    assert rep.num_clusters == 3                  # order / missing / error
    # ranked root causes: the order violation is most common (2)
    top = rep.root_causes[0]
    assert top.count == 2 and top.kind == "tool_call_order"
    # error clustered by exception class
    err_cluster = next(c for c in rep.clusters if any(k.startswith("error:")
                                                      for k in c.signature))
    assert err_cluster.signature == ("error:TimeoutError",)


def test_multi_signal_fingerprint_is_distinct():
    both = _fail_order()[:1] + [
        AssertionResult("tool_called(verify_identity)", False, "not called")]
    stored = [
        _stored(1, "a", "p", "live", False, assertions=_fail_order()),      # 1 signal
        _stored(2, "b", "p", "live", False, assertions=both),               # 2 signals
    ]
    rep = cluster_reports(stored)
    assert rep.num_clusters == 2                  # different fingerprints
    counts = sorted(c.count for c in rep.clusters)
    assert counts == [1, 1]


def test_judge_failures_bucket_by_kind():
    stored = [
        _stored(1, "a", "p", "live", False, judge_fail=True),
        _stored(2, "b", "p", "live", False, judge_fail=True),
    ]
    rep = cluster_reports(stored)
    assert rep.num_clusters == 1
    assert rep.clusters[0].signature == ("judge",)
    assert rep.root_causes[0].kind == "judge"


def test_cluster_from_store_filters_live(tmp_path):
    store = SQLiteStore(os.path.join(tmp_path, "runs.db"))
    # one live failure, one sim failure, one live pass
    live_fail = ScenarioReport("bank/live", [RunResult(
        "bank/live", ConversationTrace(), assertions=_fail_order(), passed=False)])
    sim_fail = ScenarioReport("bank/sim", [RunResult(
        "bank/sim", ConversationTrace(), assertions=_fail_order(), passed=False)])
    live_pass = ScenarioReport("bank/ok", [RunResult(
        "bank/ok", ConversationTrace(), assertions=[], passed=True)])
    store.save_batch("prod", [live_fail, live_pass], source="live")
    store.save_batch("sims", [sim_fail], source="suite")

    live_only = cluster_from_store(store, source="live")
    assert live_only.total_failures == 1          # excludes sim + the pass

    everything = cluster_from_store(store)
    assert everything.total_failures == 2         # both failures, still one cluster
    assert everything.num_clusters == 1
