"""Phase 5 — scale & concurrency.

Run many evaluations at once, reliably. ``run_scenario``/``evaluate`` are
synchronous and dominated by network-bound LLM calls (simulator + judge), so a
bounded thread pool parallelizes them well while keeping backpressure. This is
the orchestration core the build plan earmarks for Temporal — implemented here on
the standard library so it runs today under PM2 with no external server, and
factored behind a small surface (``run_batch``) that a Temporal/queue backend
could later reimplement, exactly like ``RunStore`` abstracts SQLite→Postgres.

What it provides beyond a bare ``ThreadPoolExecutor``:

  * **bounded concurrency** — a worker cap so thousands of items queue instead of
    stampeding the agent endpoint / LLM provider;
  * **retries** — transient failures (an LLM 5xx/timeout) are retried up to a cap;
  * **failure isolation** — an item that keeps failing becomes an *errored report*
    (which then clusters by exception class), never taking down the batch;
  * **streaming persistence** — each result is written to the store the moment it
    finishes, all under one ``batch_id``, so a crash mid-sweep keeps completed work;
  * **resume** — re-running a labelled sweep skips items already stored, filling
    only the gaps (a lightweight durability story short of full Temporal replay);
  * **aggregate stats** — pass-rate distribution across large N (the stochasticity
    "hard part": run each scenario N times, report the distribution).

Two ready wrappers sit on top: ``run_scenarios`` (concurrent sim sweep) and
``ingest_files`` (bulk live-call backfill → feeds the failure-clustering view).
"""

from __future__ import annotations

import os
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable, Optional

from .runner import RunResult, Scenario, ScenarioReport, evaluate
from .store import RunStore
from .trace import ConversationTrace

__all__ = [
    "ItemResult", "BatchResult", "run_batch", "run_scenarios", "ingest_files",
]


def _default_workers() -> int:
    # I/O-bound (network LLM calls) → oversubscribe cores, but stay bounded.
    return min(32, (os.cpu_count() or 4) * 5)


@dataclass
class ItemResult:
    key: str
    report: Optional[ScenarioReport]
    ok: bool                       # worker produced a report (pass OR fail)
    error: Optional[str] = None    # orchestration error (retries exhausted)
    attempts: int = 1
    stored: bool = False


@dataclass
class BatchResult:
    batch_id: str
    label: str
    items: list[ItemResult] = field(default_factory=list)
    skipped: int = 0               # resumed / already-present items

    @property
    def total(self) -> int:
        return len(self.items)

    @property
    def errored(self) -> int:
        return sum(1 for i in self.items if not i.ok)

    @property
    def reports(self) -> list[ScenarioReport]:
        return [i.report for i in self.items if i.report is not None]

    @property
    def passed_reports(self) -> int:
        return sum(1 for r in self.reports if r.passed)

    @property
    def failed_reports(self) -> int:
        return len(self.reports) - self.passed_reports

    @property
    def pass_rate(self) -> float:
        rs = self.reports
        return self.passed_reports / len(rs) if rs else 0.0

    @property
    def distribution(self) -> list[float]:
        """Per-scenario pass-rate (each scenario may have run N times)."""
        return [r.pass_rate for r in self.reports]

    @property
    def total_runs(self) -> int:
        return sum(len(r.runs) for r in self.reports)


ProgressFn = Callable[[int, int, ItemResult], None]


def run_batch(items: list, worker: Callable[[object], ScenarioReport], *,
              key_fn: Callable[[object], str],
              store: Optional[RunStore] = None,
              suite: str = "batch", source: str = "suite",
              max_workers: Optional[int] = None, max_retries: int = 1,
              on_progress: Optional[ProgressFn] = None,
              resume: bool = False) -> BatchResult:
    """Run ``worker(item)`` across a bounded pool, persisting each result.

    ``worker`` returns a ``ScenarioReport``. ``key_fn(item)`` gives a stable id
    (used for resume and as the errored-report scenario id). Results persist
    under one ``batch_id`` labelled ``suite`` with the given ``source``.
    """
    max_workers = max_workers or _default_workers()
    batch_id = uuid.uuid4().hex[:12]

    done_keys: set = set()
    if resume and store is not None:
        done_keys = {s.scenario_id
                     for s in store.list_reports(suite=suite, limit=1_000_000)}
    pending = [it for it in items if key_fn(it) not in done_keys]
    skipped = len(items) - len(pending)
    result = BatchResult(batch_id, suite, skipped=skipped)
    total = len(pending)

    def attempt(item) -> ItemResult:
        key = key_fn(item)
        last_err: Optional[str] = None
        for a in range(1, max_retries + 2):        # 1 initial try + max_retries
            try:
                report = worker(item)
                return ItemResult(key, report, ok=True, attempts=a)
            except Exception as e:                 # transient → retry; final → isolate
                last_err = repr(e)
        err_report = ScenarioReport(key, [RunResult(
            key, ConversationTrace(scenario_id=key), passed=False, error=last_err)])
        return ItemResult(key, err_report, ok=False, error=last_err,
                          attempts=max_retries + 1)

    completed = 0
    if pending:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(attempt, it) for it in pending]
            for fut in as_completed(futures):
                res = fut.result()
                # Persist on the consuming thread → serialized writes, no store
                # contention, all under the shared batch_id.
                if store is not None and res.report is not None:
                    try:
                        store.save_batch(suite, [res.report], source=source,
                                         batch_id=batch_id)
                        res.stored = True
                    except Exception as e:
                        res.error = (res.error or "") + f" [store: {e!r}]"
                result.items.append(res)
                completed += 1
                if on_progress:
                    on_progress(completed, total, res)
    return result


# --------------------------------------------------------------------------- #
# Ready-made wrappers
# --------------------------------------------------------------------------- #
def run_scenarios(scenarios: list[Scenario], *, store: Optional[RunStore] = None,
                  suite: str = "sweep", max_workers: Optional[int] = None,
                  max_retries: int = 1, on_progress: Optional[ProgressFn] = None,
                  resume: bool = False) -> BatchResult:
    """Concurrently ``evaluate`` each scenario (honoring its own ``runs`` for
    pass-rate) and persist. The scale path for large sim sweeps."""
    return run_batch(
        scenarios, worker=evaluate, key_fn=lambda s: s.id, store=store,
        suite=suite, source="suite", max_workers=max_workers,
        max_retries=max_retries, on_progress=on_progress, resume=resume)


def ingest_files(paths: list[str], *, store: Optional[RunStore] = None,
                 checks: Optional[Callable] = None, judge=None, rubric: str = "",
                 suite: str = "backfill", max_workers: Optional[int] = None,
                 on_progress: Optional[ProgressFn] = None,
                 resume: bool = False) -> BatchResult:
    """Bulk-ingest recorded call logs concurrently (Phase 6 backfill at Phase 5
    scale). Each file is normalized + evaluated with the shared policy, then
    persisted as ``source="live"`` — landing straight in the clustering view."""
    from .ingest import ingest_call

    def worker(path: str) -> ScenarioReport:
        sid = os.path.splitext(os.path.basename(path))[0]
        # persist=False: the orchestrator persists uniformly under one batch_id.
        res = ingest_call(path, scenario_id=sid, suite=suite, checks=checks,
                          judge=judge, rubric=rubric, store=None, persist=False)
        return res.report

    return run_batch(
        paths, worker=worker,
        key_fn=lambda p: os.path.splitext(os.path.basename(p))[0], store=store,
        suite=suite, source="live", max_workers=max_workers, max_retries=0,
        on_progress=on_progress, resume=resume)
