"""Persistence layer — durable storage for traces + eval results.

This is the shared foundation for Phase 5 (scale/orchestration needs somewhere
to write thousands of run inputs/outputs) and Phase 6 (production observability
re-runs the eval engine over *stored* traces and clusters failures). The
dashboard reads from it to show run history instead of only on-demand runs.

Design:
  * ``RunStore`` is a thin interface. The default ``SQLiteStore`` is
    **stdlib-only** (``sqlite3``) so Agentmark's dependency-free core still runs
    under PM2 with no extra installs. A Postgres/ClickHouse backend can
    implement the same interface later for scale — nothing else changes.
  * A *batch* is one submission (e.g. a dashboard "Run" of a suite, or an
    ingest of live calls): it groups the ``ScenarioReport``s produced together.
  * The full report (including every run's ``ConversationTrace``) is stored as a
    JSON payload; summary columns (passed, pass_rate, source, timestamps) are
    indexed for fast listing and future failure queries.

Serialization round-trips ``ScenarioReport`` ⇄ ``dict`` losslessly so a stored
report renders identically to a fresh one.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from .assertions import AssertionResult
from .judge import JudgeResult
from .runner import RunResult, ScenarioReport
from .trace import ConversationTrace, Role, ToolCall, ToolResult, Turn

__all__ = [
    "RunStore", "SQLiteStore", "StoredReport", "open_store",
    "serialize_report", "deserialize_report",
]


# --------------------------------------------------------------------------- #
# Serialization: ScenarioReport <-> dict
# --------------------------------------------------------------------------- #
def _trace_from_dict(d: dict) -> ConversationTrace:
    turns = []
    for t in d.get("turns", []):
        role = t.get("role", "agent")
        role = role if isinstance(role, Role) else Role(role)
        turns.append(Turn(
            role=role,
            content=t.get("content", ""),
            tool_calls=[ToolCall(**tc) for tc in t.get("tool_calls", [])],
            tool_results=[ToolResult(**tr) for tr in t.get("tool_results", [])],
            ts_ms=t.get("ts_ms"),
            latency_ms=t.get("latency_ms"),
            audio=t.get("audio"),
            meta=t.get("meta", {}) or {},
        ))
    return ConversationTrace(
        scenario_id=d.get("scenario_id", ""),
        turns=turns,
        meta=d.get("meta", {}) or {},
    )


def _run_to_dict(r: RunResult) -> dict:
    return {
        "scenario_id": r.scenario_id,
        "trace": r.trace.to_dict(),
        "assertions": [
            {"name": a.name, "passed": a.passed, "detail": a.detail}
            for a in r.assertions
        ],
        "judge": (
            {"passed": r.judge.passed, "score": r.judge.score,
             "reasoning": r.judge.reasoning}
            if r.judge else None
        ),
        "passed": r.passed,
        "error": r.error,
    }


def _run_from_dict(d: dict) -> RunResult:
    judge = d.get("judge")
    return RunResult(
        scenario_id=d.get("scenario_id", ""),
        trace=_trace_from_dict(d.get("trace", {})),
        assertions=[AssertionResult(**a) for a in d.get("assertions", [])],
        judge=JudgeResult(**judge) if judge else None,
        passed=bool(d.get("passed", False)),
        error=d.get("error"),
    )


def serialize_report(report: ScenarioReport) -> dict:
    return {
        "scenario_id": report.scenario_id,
        "description": report.description,
        "runs": [_run_to_dict(r) for r in report.runs],
    }


def deserialize_report(d: dict) -> ScenarioReport:
    return ScenarioReport(
        scenario_id=d.get("scenario_id", ""),
        runs=[_run_from_dict(r) for r in d.get("runs", [])],
        description=d.get("description", ""),
    )


# --------------------------------------------------------------------------- #
# Store interface + row type
# --------------------------------------------------------------------------- #
@dataclass
class StoredReport:
    """A persisted report plus its summary metadata (what listings show)."""
    id: int
    batch_id: str
    suite: str
    scenario_id: str
    source: str          # 'suite' | 'live' | ...
    passed: bool
    pass_rate: float
    num_runs: int
    created_at: str      # ISO-8601 UTC
    report: ScenarioReport


class RunStore(ABC):
    """Durable store for eval results. Swap SQLite → Postgres by reimplementing."""

    @abstractmethod
    def save_batch(self, suite: str, reports: list[ScenarioReport],
                   source: str = "suite", batch_id: Optional[str] = None) -> str:
        """Persist a group of reports; return the batch id. Pass ``batch_id`` to
        append to an existing batch (e.g. a sweep persisting items as they stream
        in); omit it to mint a fresh one."""

    @abstractmethod
    def list_reports(self, limit: int = 50, offset: int = 0,
                     suite: Optional[str] = None,
                     passed: Optional[bool] = None,
                     source: Optional[str] = None) -> list[StoredReport]:
        """Most recent first. ``report`` is populated (deserialized).

        ``passed``/``source`` are optional equality filters (e.g.
        ``passed=False, source="live"`` for production failures)."""

    @abstractmethod
    def get_report(self, report_id: int) -> Optional[StoredReport]:
        ...

    @abstractmethod
    def stats(self) -> dict:
        """Aggregate counters for the dashboard header."""

    def close(self) -> None:  # optional
        pass


# --------------------------------------------------------------------------- #
# SQLite implementation (stdlib only)
# --------------------------------------------------------------------------- #
_SCHEMA = """
CREATE TABLE IF NOT EXISTS scenario_report (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id    TEXT    NOT NULL,
    suite       TEXT    NOT NULL,
    scenario_id TEXT    NOT NULL,
    source      TEXT    NOT NULL DEFAULT 'suite',
    passed      INTEGER NOT NULL,
    pass_rate   REAL    NOT NULL,
    num_runs    INTEGER NOT NULL,
    created_at  TEXT    NOT NULL,
    payload     TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_report_created ON scenario_report(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_report_batch   ON scenario_report(batch_id);
CREATE INDEX IF NOT EXISTS idx_report_suite   ON scenario_report(suite);
CREATE INDEX IF NOT EXISTS idx_report_passed  ON scenario_report(passed);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SQLiteStore(RunStore):
    """File-backed store. Thread-safe for the dashboard's ThreadingHTTPServer:
    each call opens a short-lived connection (SQLite handles cross-thread that
    way; a single shared connection is not safe across threads)."""

    def __init__(self, path: str):
        self.path = path
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def save_batch(self, suite: str, reports: list[ScenarioReport],
                   source: str = "suite", batch_id: Optional[str] = None) -> str:
        batch_id = batch_id or uuid.uuid4().hex[:12]
        created = _now_iso()
        rows = [
            (batch_id, suite, r.scenario_id, source, int(r.passed),
             float(r.pass_rate), len(r.runs), created,
             json.dumps(serialize_report(r), default=str))
            for r in reports
        ]
        with self._conn() as c:
            c.executemany(
                "INSERT INTO scenario_report "
                "(batch_id, suite, scenario_id, source, passed, pass_rate, "
                " num_runs, created_at, payload) "
                "VALUES (?,?,?,?,?,?,?,?,?)", rows)
        return batch_id

    def _row_to_stored(self, row: sqlite3.Row, with_report: bool = True) -> StoredReport:
        return StoredReport(
            id=row["id"],
            batch_id=row["batch_id"],
            suite=row["suite"],
            scenario_id=row["scenario_id"],
            source=row["source"],
            passed=bool(row["passed"]),
            pass_rate=row["pass_rate"],
            num_runs=row["num_runs"],
            created_at=row["created_at"],
            report=deserialize_report(json.loads(row["payload"]))
            if with_report else None,  # type: ignore[arg-type]
        )

    def list_reports(self, limit: int = 50, offset: int = 0,
                     suite: Optional[str] = None,
                     passed: Optional[bool] = None,
                     source: Optional[str] = None) -> list[StoredReport]:
        q = "SELECT * FROM scenario_report"
        clauses: list[str] = []
        params: list = []
        if suite:
            clauses.append("suite = ?")
            params.append(suite)
        if passed is not None:
            clauses.append("passed = ?")
            params.append(int(passed))
        if source:
            clauses.append("source = ?")
            params.append(source)
        if clauses:
            q += " WHERE " + " AND ".join(clauses)
        q += " ORDER BY id DESC LIMIT ? OFFSET ?"
        params += [limit, offset]
        with self._conn() as c:
            rows = c.execute(q, params).fetchall()
        return [self._row_to_stored(r) for r in rows]

    def get_report(self, report_id: int) -> Optional[StoredReport]:
        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM scenario_report WHERE id = ?", (report_id,)
            ).fetchone()
        return self._row_to_stored(row) if row else None

    def stats(self) -> dict:
        with self._conn() as c:
            row = c.execute(
                "SELECT COUNT(*) AS n, "
                "       COALESCE(SUM(passed), 0) AS passed, "
                "       COUNT(DISTINCT batch_id) AS batches, "
                "       COUNT(DISTINCT suite) AS suites "
                "FROM scenario_report"
            ).fetchone()
        n = row["n"] or 0
        return {
            "reports": n,
            "passed": row["passed"] or 0,
            "failed": n - (row["passed"] or 0),
            "batches": row["batches"] or 0,
            "suites": row["suites"] or 0,
        }


def open_store(path: Optional[str] = None) -> RunStore:
    """Open the default SQLite store. Path precedence: arg → ``AGENTMARK_DB`` env
    → ``~/.agentmark/runs.db``."""
    path = path or os.environ.get("AGENTMARK_DB") or \
        os.path.expanduser("~/.agentmark/runs.db")
    return SQLiteStore(path)
