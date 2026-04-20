"""
Data Lineage & Audit Trail Logger.

In regulated manufacturing environments (ISO 13485, AS9100, IATF 16949) every AI
decision and data transformation must have traceable provenance.  This module
persists that audit trail to a local SQLite database so that reviewers can
reconstruct:
  - Which pipeline run produced which Silver / Gold data.
  - Which tool calls the agent made and why.
  - What inputs led to each RCA conclusion.
"""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.settings import AUDIT_DB_PATH, ensure_directories


# ── Schema ────────────────────────────────────────────────────────────────────
_DDL = """
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id          TEXT PRIMARY KEY,
    pipeline_name   TEXT NOT NULL,
    stage           TEXT NOT NULL,          -- bronze | silver | gold
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    status          TEXT NOT NULL DEFAULT 'running',   -- running | success | failed
    input_path      TEXT,
    output_path     TEXT,
    rows_processed  INTEGER,
    metadata        TEXT                    -- JSON blob for extra info
);

CREATE TABLE IF NOT EXISTS agent_steps (
    step_id         TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL,
    step_number     INTEGER NOT NULL,
    step_type       TEXT NOT NULL,          -- tool_call | llm_reasoning | synthesis
    tool_name       TEXT,
    inputs          TEXT,                   -- JSON
    outputs         TEXT,                   -- JSON
    reasoning       TEXT,                   -- The "why" — agent's internal rationale
    timestamp       TEXT NOT NULL,
    duration_ms     INTEGER
);

CREATE TABLE IF NOT EXISTS rca_reports (
    report_id       TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL,
    query           TEXT NOT NULL,
    conclusion      TEXT,
    confidence      TEXT,
    supporting_data TEXT,                   -- JSON
    created_at      TEXT NOT NULL
);
"""


@contextmanager
def _db():
    ensure_directories()
    conn = sqlite3.connect(str(AUDIT_DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(_DDL)
        yield conn
        conn.commit()
    finally:
        conn.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── Pipeline lineage ──────────────────────────────────────────────────────────
class PipelineRun:
    """Context manager that records the lifecycle of a pipeline stage."""

    def __init__(
        self,
        pipeline_name: str,
        stage: str,
        input_path: str | None = None,
        output_path: str | None = None,
        metadata: dict | None = None,
    ):
        self.run_id = str(uuid.uuid4())
        self.pipeline_name = pipeline_name
        self.stage = stage
        self.input_path = input_path
        self.output_path = output_path
        self.metadata = metadata or {}
        self._started_at = _now()
        self.rows_processed: int | None = None

    def __enter__(self) -> "PipelineRun":
        with _db() as conn:
            conn.execute(
                """INSERT INTO pipeline_runs
                   (run_id, pipeline_name, stage, started_at, status, input_path, output_path, metadata)
                   VALUES (?, ?, ?, ?, 'running', ?, ?, ?)""",
                (
                    self.run_id,
                    self.pipeline_name,
                    self.stage,
                    self._started_at,
                    self.input_path,
                    self.output_path,
                    json.dumps(self.metadata),
                ),
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        status = "failed" if exc_type else "success"
        with _db() as conn:
            conn.execute(
                """UPDATE pipeline_runs
                   SET finished_at=?, status=?, rows_processed=?
                   WHERE run_id=?""",
                (_now(), status, self.rows_processed, self.run_id),
            )
        if exc_type:
            return False  # re-raise
        return None


# ── Agent step logger ─────────────────────────────────────────────────────────
class AgentAuditLogger:
    """Logs every tool call and reasoning step the agent takes."""

    def __init__(self, session_id: str | None = None):
        self.session_id = session_id or str(uuid.uuid4())
        self._step_counter = 0

    def log_step(
        self,
        step_type: str,
        reasoning: str = "",
        tool_name: str | None = None,
        inputs: Any = None,
        outputs: Any = None,
        duration_ms: int | None = None,
    ) -> str:
        self._step_counter += 1
        step_id = str(uuid.uuid4())
        with _db() as conn:
            conn.execute(
                """INSERT INTO agent_steps
                   (step_id, session_id, step_number, step_type, tool_name,
                    inputs, outputs, reasoning, timestamp, duration_ms)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    step_id,
                    self.session_id,
                    self._step_counter,
                    step_type,
                    tool_name,
                    json.dumps(inputs) if inputs is not None else None,
                    json.dumps(outputs) if outputs is not None else None,
                    reasoning,
                    _now(),
                    duration_ms,
                ),
            )
        return step_id

    def log_rca_report(
        self,
        query: str,
        conclusion: str,
        confidence: str,
        supporting_data: dict,
    ) -> str:
        report_id = str(uuid.uuid4())
        with _db() as conn:
            conn.execute(
                """INSERT INTO rca_reports
                   (report_id, session_id, query, conclusion, confidence, supporting_data, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    report_id,
                    self.session_id,
                    query,
                    conclusion,
                    confidence,
                    json.dumps(supporting_data),
                    _now(),
                ),
            )
        return report_id


# ── Query helpers ─────────────────────────────────────────────────────────────
def get_pipeline_history(limit: int = 20) -> list[dict]:
    with _db() as conn:
        rows = conn.execute(
            "SELECT * FROM pipeline_runs ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_agent_session(session_id: str) -> list[dict]:
    with _db() as conn:
        rows = conn.execute(
            "SELECT * FROM agent_steps WHERE session_id=? ORDER BY step_number",
            (session_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_rca_reports(limit: int = 10) -> list[dict]:
    with _db() as conn:
        rows = conn.execute(
            "SELECT * FROM rca_reports ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]
