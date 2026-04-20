"""
Tests for pipelines/silver_refinement.py

Claude API is mocked — no real API calls made in unit tests.
Integration tests (marked @pytest.mark.integration) hit the live API.

Verifies:
  - Service note parsing produces correct structured columns
  - List columns are pipe-delimited in output Parquet
  - Quality complaint cleaning adds defect_rate_pct and is_above_kpi
  - Sensor log deduplication and UTC normalisation
  - Delta log (_delta_log/) is written alongside Parquet
  - Pipeline runs recorded in the lineage DB
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from tests.conftest import MOCK_CLAUDE_PARSED_NOTE


class TestSilverServiceNotes:
    @pytest.fixture(autouse=True)
    def patch_paths(self, tmp_bronze, tmp_silver, tmp_audit_db, monkeypatch):
        import config.settings as s
        monkeypatch.setattr(s, "BRONZE_SERVICE_NOTES", tmp_bronze["service_notes"])
        monkeypatch.setattr(s, "SILVER_SERVICE_NOTES", tmp_silver["service_notes"])
        monkeypatch.setattr(s, "AUDIT_DB_PATH", tmp_audit_db)

        import importlib
        import pipelines.silver_refinement as sr
        importlib.reload(sr)
        self.sr = sr
        self.silver_out = tmp_silver["service_notes"]

    def test_parsing_produces_parquet(self, mock_claude_client):
        self.sr.process_service_notes(mock_claude_client)
        assert (self.silver_out / "part-00000.parquet").exists()

    def test_parquet_has_one_row(self, mock_claude_client):
        self.sr.process_service_notes(mock_claude_client)
        df = pd.read_parquet(str(self.silver_out / "part-00000.parquet"))
        assert len(df) == 1

    def test_required_columns_present(self, mock_claude_client):
        self.sr.process_service_notes(mock_claude_client)
        df = pd.read_parquet(str(self.silver_out / "part-00000.parquet"))
        required = {"sn_id", "date", "machine_id", "line", "root_cause_summary", "risk_level"}
        assert required.issubset(set(df.columns))

    def test_sn_id_correct(self, mock_claude_client):
        self.sr.process_service_notes(mock_claude_client)
        df = pd.read_parquet(str(self.silver_out / "part-00000.parquet"))
        assert df.iloc[0]["sn_id"] == "SN-TEST-0001"

    def test_list_columns_pipe_delimited(self, mock_claude_client):
        self.sr.process_service_notes(mock_claude_client)
        df = pd.read_parquet(str(self.silver_out / "part-00000.parquet"))
        assert "|" in str(df.iloc[0]["actions_taken"])

    def test_delta_log_written(self, mock_claude_client):
        self.sr.process_service_notes(mock_claude_client)
        log_dir = self.silver_out / "_delta_log"
        assert log_dir.exists()
        log_files = list(log_dir.glob("*.json"))
        assert len(log_files) == 1

    def test_delta_log_content(self, mock_claude_client):
        self.sr.process_service_notes(mock_claude_client)
        log_file = next((self.silver_out / "_delta_log").glob("*.json"))
        entry = json.loads(log_file.read_text())
        assert "commitInfo" in entry
        assert entry["add"]["dataChange"] is True

    def test_empty_directory_returns_zero(self, mock_claude_client, tmp_path, monkeypatch):
        empty_dir = tmp_path / "empty_notes"
        empty_dir.mkdir()
        import config.settings as s
        monkeypatch.setattr(s, "BRONZE_SERVICE_NOTES", empty_dir)
        import importlib
        import pipelines.silver_refinement as sr
        importlib.reload(sr)
        result = sr.process_service_notes(mock_claude_client)
        assert result == 0

    @pytest.mark.integration
    def test_real_claude_parses_service_note(self, tmp_bronze, tmp_silver, monkeypatch):
        """Calls the real Claude API — only runs when ANTHROPIC_API_KEY is set."""
        import anthropic
        from config.settings import ANTHROPIC_API_KEY, CLAUDE_MODEL
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        result = self.sr.process_service_notes(client)
        assert result == 1


class TestSilverQualityComplaints:
    @pytest.fixture(autouse=True)
    def patch_paths(self, tmp_bronze, tmp_silver, tmp_audit_db, monkeypatch):
        import config.settings as s
        monkeypatch.setattr(s, "BRONZE_QUALITY_COMPLAINTS", tmp_bronze["quality_complaints"])
        monkeypatch.setattr(s, "SILVER_QUALITY_COMPLAINTS", tmp_silver["quality_complaints"])
        monkeypatch.setattr(s, "AUDIT_DB_PATH", tmp_audit_db)

        import importlib
        import pipelines.silver_refinement as sr
        importlib.reload(sr)
        self.sr = sr
        self.silver_out = tmp_silver["quality_complaints"]

    def test_parquet_created(self):
        self.sr.process_quality_complaints()
        assert (self.silver_out / "part-00000.parquet").exists()

    def test_row_count_matches_fixture(self):
        self.sr.process_quality_complaints()
        df = pd.read_parquet(str(self.silver_out / "part-00000.parquet"))
        assert len(df) == 10

    def test_defect_rate_column_added(self):
        self.sr.process_quality_complaints()
        df = pd.read_parquet(str(self.silver_out / "part-00000.parquet"))
        assert "defect_rate_pct" in df.columns
        assert df["defect_rate_pct"].between(0, 100).all()

    def test_is_above_kpi_column(self):
        self.sr.process_quality_complaints()
        df = pd.read_parquet(str(self.silver_out / "part-00000.parquet"))
        assert "is_above_kpi" in df.columns
        above = df[df["defect_count"] / df["total_inspected"] > 0.03]
        assert df.loc[above.index, "is_above_kpi"].all()

    def test_spike_rows_flagged_above_kpi(self):
        """QC-2026-04-01-0006 has 35/305 = 11.5% — must be flagged."""
        self.sr.process_quality_complaints()
        df = pd.read_parquet(str(self.silver_out / "part-00000.parquet"))
        row = df[df["complaint_id"] == "QC-2026-04-01-0006"]
        assert len(row) == 1
        assert row.iloc[0]["is_above_kpi"]

    def test_dates_are_strings(self):
        """Pandas 3.x may return StringDtype instead of object — accept both."""
        self.sr.process_quality_complaints()
        df = pd.read_parquet(str(self.silver_out / "part-00000.parquet"))
        assert df["date"].apply(lambda x: isinstance(x, str)).all()


class TestSilverSensorLogs:
    @pytest.fixture(autouse=True)
    def patch_paths(self, tmp_bronze, tmp_silver, tmp_audit_db, monkeypatch):
        import config.settings as s
        monkeypatch.setattr(s, "BRONZE_SENSOR_LOGS", tmp_bronze["sensor_logs"])
        monkeypatch.setattr(s, "SILVER_SENSOR_LOGS", tmp_silver["sensor_logs"])
        monkeypatch.setattr(s, "AUDIT_DB_PATH", tmp_audit_db)

        import importlib
        import pipelines.silver_refinement as sr
        importlib.reload(sr)
        self.sr = sr
        self.silver_out = tmp_silver["sensor_logs"]

    def test_parquet_created(self):
        self.sr.process_sensor_logs()
        assert (self.silver_out / "part-00000.parquet").exists()

    def test_row_count(self):
        self.sr.process_sensor_logs()
        df = pd.read_parquet(str(self.silver_out / "part-00000.parquet"))
        assert len(df) == 27  # fixture has 27 unique records

    def test_date_column_derived(self):
        self.sr.process_sensor_logs()
        df = pd.read_parquet(str(self.silver_out / "part-00000.parquet"))
        assert "date" in df.columns
        assert "hour" in df.columns

    def test_no_duplicate_timestamps(self):
        self.sr.process_sensor_logs()
        df = pd.read_parquet(str(self.silver_out / "part-00000.parquet"))
        dupes = df.duplicated(subset=["timestamp", "machine_id", "sensor"])
        assert not dupes.any(), "Duplicate (timestamp, machine, sensor) rows found"

    def test_timestamp_is_utc(self):
        self.sr.process_sensor_logs()
        df = pd.read_parquet(str(self.silver_out / "part-00000.parquet"))
        assert str(df["timestamp"].dtype) in ("datetime64[us, UTC]", "datetime64[ns, UTC]")
