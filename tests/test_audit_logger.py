"""
Tests for audit/lineage_logger.py

Verifies:
  - Pipeline runs are written and queryable
  - PipelineRun context manager sets status=success / status=failed
  - AgentAuditLogger records tool calls and reasoning steps
  - RCA reports are persisted and retrievable
  - Multiple sessions are isolated by session_id
"""

import sqlite3
import time
from pathlib import Path
from unittest.mock import patch

import pytest


class TestPipelineRun:
    @pytest.fixture(autouse=True)
    def patch_db(self, tmp_audit_db, monkeypatch):
        import config.settings as s
        monkeypatch.setattr(s, "AUDIT_DB_PATH", tmp_audit_db)
        import importlib
        import audit.lineage_logger as ll
        importlib.reload(ll)
        self.ll = ll
        self.db_path = tmp_audit_db

    def test_successful_run_recorded(self):
        with self.ll.PipelineRun("test_pipe", "bronze", input_path="/in", output_path="/out") as run:
            run.rows_processed = 42

        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM pipeline_runs WHERE pipeline_name='test_pipe'").fetchone()
        conn.close()
        assert row is not None
        assert row["status"] == "success"

    def test_failed_run_records_failed_status(self):
        with pytest.raises(ValueError):
            with self.ll.PipelineRun("fail_pipe", "silver") as run:
                raise ValueError("simulated failure")

        conn = sqlite3.connect(str(self.db_path))
        rows = conn.execute("SELECT status FROM pipeline_runs WHERE pipeline_name='fail_pipe'").fetchall()
        conn.close()
        assert rows[0][0] == "failed"

    def test_rows_processed_stored(self):
        with self.ll.PipelineRun("count_pipe", "gold") as run:
            run.rows_processed = 999

        conn = sqlite3.connect(str(self.db_path))
        row = conn.execute("SELECT rows_processed FROM pipeline_runs WHERE pipeline_name='count_pipe'").fetchone()
        conn.close()
        assert row[0] == 999

    def test_input_output_paths_stored(self):
        with self.ll.PipelineRun("path_pipe", "gold", input_path="/silver", output_path="/gold"):
            pass

        conn = sqlite3.connect(str(self.db_path))
        row = conn.execute("SELECT input_path, output_path FROM pipeline_runs WHERE pipeline_name='path_pipe'").fetchone()
        conn.close()
        assert row[0] == "/silver"
        assert row[1] == "/gold"

    def test_get_pipeline_history_returns_entries(self):
        with self.ll.PipelineRun("hist_pipe", "bronze"):
            pass
        history = self.ll.get_pipeline_history(limit=10)
        names = [h["pipeline_name"] for h in history]
        assert "hist_pipe" in names

    def test_run_id_is_unique(self):
        with self.ll.PipelineRun("unique_a", "bronze"):
            pass
        with self.ll.PipelineRun("unique_b", "silver"):
            pass
        history = self.ll.get_pipeline_history(limit=10)
        ids = [h["run_id"] for h in history]
        assert len(ids) == len(set(ids))


class TestAgentAuditLogger:
    @pytest.fixture(autouse=True)
    def patch_db(self, tmp_audit_db, monkeypatch):
        import config.settings as s
        monkeypatch.setattr(s, "AUDIT_DB_PATH", tmp_audit_db)
        import importlib
        import audit.lineage_logger as ll
        importlib.reload(ll)
        self.ll = ll
        self.db_path = tmp_audit_db

    def test_tool_call_step_recorded(self):
        logger = self.ll.AgentAuditLogger(session_id="sess-001")
        logger.log_step(
            step_type="tool_call",
            tool_name="query_delta_lake",
            reasoning="Need to find defect counts",
            inputs={"question": "defects on Line-A"},
            outputs={"rows": 10},
            duration_ms=250,
        )

        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM agent_steps WHERE session_id='sess-001'"
        ).fetchall()
        conn.close()
        assert len(rows) == 1
        assert rows[0]["step_type"] == "tool_call"
        assert rows[0]["tool_name"] == "query_delta_lake"

    def test_step_counter_increments(self):
        logger = self.ll.AgentAuditLogger(session_id="sess-002")
        for i in range(3):
            logger.log_step(step_type="tool_call", tool_name=f"tool_{i}")

        conn = sqlite3.connect(str(self.db_path))
        rows = conn.execute(
            "SELECT step_number FROM agent_steps WHERE session_id='sess-002' ORDER BY step_number"
        ).fetchall()
        conn.close()
        assert [r[0] for r in rows] == [1, 2, 3]

    def test_synthesis_step_no_tool_name(self):
        logger = self.ll.AgentAuditLogger(session_id="sess-003")
        logger.log_step(step_type="synthesis", reasoning="Final answer produced")

        conn = sqlite3.connect(str(self.db_path))
        row = conn.execute(
            "SELECT tool_name, step_type FROM agent_steps WHERE session_id='sess-003'"
        ).fetchone()
        conn.close()
        assert row[1] == "synthesis"
        assert row[0] is None

    def test_rca_report_recorded(self):
        logger = self.ll.AgentAuditLogger(session_id="sess-004")
        rid = logger.log_rca_report(
            query="Why did Line-A defects spike?",
            conclusion="MDU-A01 overheating",
            confidence="High",
            supporting_data={"sensor_anomalies": 3, "defect_rows": 12},
        )

        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM rca_reports WHERE report_id=?", (rid,)
        ).fetchone()
        conn.close()
        assert row is not None
        assert row["query"] == "Why did Line-A defects spike?"
        assert row["conclusion"] == "MDU-A01 overheating"
        assert row["confidence"] == "High"

    def test_sessions_isolated(self):
        l1 = self.ll.AgentAuditLogger(session_id="sess-A")
        l2 = self.ll.AgentAuditLogger(session_id="sess-B")
        l1.log_step(step_type="tool_call", tool_name="tool_a")
        l2.log_step(step_type="tool_call", tool_name="tool_b")

        steps_a = self.ll.get_agent_session("sess-A")
        steps_b = self.ll.get_agent_session("sess-B")
        assert len(steps_a) == 1
        assert len(steps_b) == 1
        assert steps_a[0]["tool_name"] == "tool_a"
        assert steps_b[0]["tool_name"] == "tool_b"

    def test_get_rca_reports_returns_entries(self):
        logger = self.ll.AgentAuditLogger(session_id="sess-005")
        logger.log_rca_report(
            query="test query",
            conclusion="test conclusion",
            confidence="Medium",
            supporting_data={},
        )
        reports = self.ll.get_rca_reports(limit=5)
        assert any(r["query"] == "test query" for r in reports)
