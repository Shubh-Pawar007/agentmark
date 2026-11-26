"""Phase 6 — failure clustering.

Given stored failures (synthetic or ingested-live), group them into root-cause
buckets and rank the underlying causes, so a human sees *"37 calls failed because
the agent skipped verify_identity"* instead of 37 individual reports.

Approach: deterministic, stdlib-only — no embeddings. Agentmark's failure signals
are already *structured*, which makes them better cluster keys than free text:

  * a failed **assertion** carries a canonical ``name`` (check kind + expected
    config, e.g. ``tool_call_order(['verify_identity', 'get_balance'])``) — two
    calls that break the same rule share the same name exactly;
  * a crashing run carries an **error** repr — we key it by exception *class*;
  * a **judge** rejection is subjective — bucketed by kind, with sample reasons.

A failure's *fingerprint* is the set of its failing-signal keys. Reports with the
same fingerprint form one cluster (same combination of things went wrong). We also
roll every individual signal up into a ranked "top root causes" list — the fastest
read on what is breaking most.

This complements ingestion (``ingest.py``): ingest lands live failures in the
store; clustering tells you which ones are the *same* problem.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from .runner import RunResult
from .store import RunStore, StoredReport

__all__ = [
    "Signal", "FailureMember", "Cluster", "RootCause", "ClusterReport",
    "failure_signals", "cluster_reports", "cluster_from_store",
]

_EXC_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)")


@dataclass(frozen=True)
class Signal:
    """One reason a run failed."""
    kind: str          # 'assertion' check kind, or 'error' / 'judge'
    key: str           # canonical grouping key (stable across identical failures)
    detail: str = ""   # human detail (varies per instance; not part of the key)


def _assertion_kind(name: str) -> str:
    # 'tool_call_order([...])' -> 'tool_call_order'
    return name.split("(", 1)[0].strip() or name


def _exc_class(error_repr: str) -> str:
    m = _EXC_RE.match(error_repr.strip())
    return m.group(1).split(".")[-1] if m else "Error"


def _representative_run(report) -> Optional[RunResult]:
    if not report.runs:
        return None
    return next((r for r in report.runs if not r.passed), report.runs[0])


def failure_signals(run: RunResult) -> list[Signal]:
    """Every reason ``run`` failed, as canonical signals (empty if it passed)."""
    sigs: list[Signal] = []
    if run.error:
        sigs.append(Signal("error", f"error:{_exc_class(run.error)}", run.error))
    for a in run.assertions:
        if not a.passed:
            sigs.append(Signal(_assertion_kind(a.name), a.name, a.detail))
    if run.judge and not run.judge.passed:
        sigs.append(Signal("judge", "judge", run.judge.reasoning))
    return sigs


@dataclass
class FailureMember:
    report_id: int
    scenario_id: str
    suite: str
    source: str
    created_at: str


@dataclass
class Cluster:
    signature: tuple            # sorted tuple of signal keys (the fingerprint)
    members: list[FailureMember] = field(default_factory=list)
    kinds: set = field(default_factory=set)
    suites: set = field(default_factory=set)
    sources: set = field(default_factory=set)
    sample_details: list = field(default_factory=list)   # up to a few, de-duped

    @property
    def count(self) -> int:
        return len(self.members)

    @property
    def label(self) -> str:
        if self.signature == ("(unclassified)",):
            return "unclassified failure"
        return "  +  ".join(self.signature)

    @property
    def representative(self) -> Optional[FailureMember]:
        return self.members[0] if self.members else None

    @property
    def first_seen(self) -> str:
        return min((m.created_at for m in self.members), default="")

    @property
    def last_seen(self) -> str:
        return max((m.created_at for m in self.members), default="")


@dataclass
class RootCause:
    key: str
    kind: str
    count: int
    suites: set = field(default_factory=set)
    sources: set = field(default_factory=set)
    example_report_id: Optional[int] = None
    sample_detail: str = ""


@dataclass
class ClusterReport:
    total_failures: int
    clusters: list[Cluster]      # sorted by count desc
    root_causes: list[RootCause]  # sorted by count desc

    @property
    def num_clusters(self) -> int:
        return len(self.clusters)


def cluster_reports(stored: list[StoredReport]) -> ClusterReport:
    """Cluster the *failed* reports among ``stored`` into root-cause buckets."""
    clusters: dict[tuple, Cluster] = {}
    causes: dict[str, RootCause] = {}
    total = 0

    for s in stored:
        if s.passed:
            continue
        run = _representative_run(s.report)
        if run is None:
            continue
        total += 1
        sigs = failure_signals(run)
        keys = sorted({sig.key for sig in sigs}) or ["(unclassified)"]
        fingerprint = tuple(keys)

        member = FailureMember(s.id, s.scenario_id, s.suite, s.source, s.created_at)
        cl = clusters.get(fingerprint)
        if cl is None:
            cl = clusters[fingerprint] = Cluster(fingerprint)
        cl.members.append(member)
        cl.suites.add(s.suite)
        cl.sources.add(s.source)
        for sig in sigs:
            cl.kinds.add(sig.kind)
            if sig.detail and sig.detail not in cl.sample_details \
                    and len(cl.sample_details) < 3:
                cl.sample_details.append(sig.detail)

        # roll each individual signal into the ranked root-cause list
        for sig in sigs:
            rc = causes.get(sig.key)
            if rc is None:
                rc = causes[sig.key] = RootCause(sig.key, sig.kind, 0,
                                                 example_report_id=s.id,
                                                 sample_detail=sig.detail)
            rc.count += 1
            rc.suites.add(s.suite)
            rc.sources.add(s.source)

    cluster_list = sorted(clusters.values(),
                          key=lambda c: (-c.count, c.label))
    cause_list = sorted(causes.values(), key=lambda r: (-r.count, r.key))
    return ClusterReport(total, cluster_list, cause_list)


def cluster_from_store(store: RunStore, *, source: Optional[str] = None,
                       suite: Optional[str] = None,
                       limit: int = 10000) -> ClusterReport:
    """Convenience: pull failed reports from the store and cluster them.

    ``source="live"`` narrows to ingested production failures (the Phase 6
    observability use case); omit it to cluster synthetic + live together."""
    failed = store.list_reports(limit=limit, passed=False, source=source,
                                suite=suite)
    return cluster_reports(failed)
