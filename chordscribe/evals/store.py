"""Local run history in SQLite (ADR-028). Gitignored; the dashboard (Phase 6) reads it.

Two tables: ``runs`` (one row per eval run, full JSON report included) and
``item_metrics`` (long format: run, item, metric, value) for slicing in SQL.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from chordscribe.evals.runner import EvalRun

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    git_sha TEXT,
    git_dirty INTEGER NOT NULL,
    config_hash TEXT NOT NULL,
    dataset_hash TEXT NOT NULL,
    portable INTEGER NOT NULL,
    max_duration_s REAL NOT NULL,
    report_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS item_metrics (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    item_id TEXT NOT NULL,
    difficulty TEXT, genre TEXT, label_quality TEXT,
    metric TEXT NOT NULL,
    value REAL,
    PRIMARY KEY (run_id, item_id, metric)
);
CREATE INDEX IF NOT EXISTS idx_runs_sha ON runs(git_sha, config_hash);
CREATE TABLE IF NOT EXISTS correction_reviews (
    run_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    correction_index INTEGER NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('accept', 'reject')),
    note TEXT,
    reviewed_at TEXT NOT NULL,
    PRIMARY KEY (run_id, item_id, correction_index)
);
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def save_run(conn: sqlite3.Connection, run: EvalRun) -> None:
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)",
            (run.run_id, run.name, run.created_at.isoformat(), run.git_sha, int(run.git_dirty),
             run.config_hash, run.dataset_hash, int(run.portable), run.max_duration_s,
             run.model_dump_json()))
        conn.executemany(
            "INSERT OR REPLACE INTO item_metrics VALUES (?,?,?,?,?,?,?)",
            [(run.run_id, r.id, r.tags.get("difficulty"), r.tags.get("genre"),
              r.tags.get("label_quality"), metric, value)
             for r in run.items if r.skipped is None for metric, value in r.metrics.items()])


def list_runs(conn: sqlite3.Connection, limit: int = 20) -> list[tuple[str, ...]]:
    return conn.execute(
        "SELECT run_id, name, created_at, git_sha, config_hash, dataset_hash FROM runs "
        "ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()


def save_review(conn: sqlite3.Connection, run_id: str, item_id: str, index: int,
                verdict: str, note: str | None) -> None:
    """Human verdict on one LLM correction (ADR-048); re-reviewing overwrites."""
    from datetime import UTC, datetime

    with conn:
        conn.execute("INSERT OR REPLACE INTO correction_reviews VALUES (?,?,?,?,?,?)",
                     (run_id, item_id, index, verdict, note, datetime.now(UTC).isoformat()))


def list_reviews(conn: sqlite3.Connection, run_id: str, item_id: str
                 ) -> dict[int, dict[str, str | None]]:
    rows = conn.execute("SELECT correction_index, verdict, note, reviewed_at FROM "
                        "correction_reviews WHERE run_id = ? AND item_id = ?",
                        (run_id, item_id)).fetchall()
    return {i: {"verdict": v, "note": n, "reviewed_at": t} for i, v, n, t in rows}


def load_run(conn: sqlite3.Connection, run_id: str) -> EvalRun:
    row = conn.execute("SELECT report_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise KeyError(run_id)
    return EvalRun.model_validate_json(row[0])
