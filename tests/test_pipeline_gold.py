"""
Tests for pipelines/gold_unification.py

Verifies:
  - Gold table is produced by DuckDB JOIN of all three Silver tables
  - All sensor readings are preserved (LEFT JOIN — no data dropped)
  - Complaint and service note columns are populated for matching rows
  - has_complaint / has_service_note flags are accurate
  - Delta log versioning entry is written
  - Row count and column count are as expected
"""

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


class TestGoldUnification:
    @pytest.fixture(autouse=True)
    def patch_paths(
        self,
        tmp_silver,
        tmp_gold,
        tmp_audit_db,
        silver_sensors_df,
        silver_complaints_df,
        silver_service_notes_df,
        monkeypatch,
    ):
        # Write Silver Parquet files to temp dirs
        def _write(df, path):
            path.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(df, preserve_index=False),
                           str(path / "part-00000.parquet"))

        _write(silver_sensors_df, tmp_silver["sensor_logs"])
        _write(silver_complaints_df, tmp_silver["quality_complaints"])
        _write(silver_service_notes_df, tmp_silver["service_notes"])

        import config.settings as s
        monkeypatch.setattr(s, "SILVER_SENSOR_LOGS", tmp_silver["sensor_logs"])
        monkeypatch.setattr(s, "SILVER_QUALITY_COMPLAINTS", tmp_silver["quality_complaints"])
        monkeypatch.setattr(s, "SILVER_SERVICE_NOTES", tmp_silver["service_notes"])
        monkeypatch.setattr(s, "GOLD_INCIDENTS", tmp_gold)
        monkeypatch.setattr(s, "AUDIT_DB_PATH", tmp_audit_db)

        import importlib
        import pipelines.gold_unification as gu
        importlib.reload(gu)
        self.gu = gu
        self.gold_path = tmp_gold

    def test_gold_parquet_created(self):
        self.gu.run_gold_unification()
        assert (self.gold_path / "part-00000.parquet").exists()

    def test_delta_log_created(self):
        self.gu.run_gold_unification()
        assert (self.gold_path / "_delta_log").exists()

    def test_no_sensor_rows_dropped(self, silver_sensors_df):
        """LEFT JOIN must preserve all sensor rows."""
        self.gu.run_gold_unification()
        gold = pd.read_parquet(str(self.gold_path / "part-00000.parquet"))
        assert len(gold) >= len(silver_sensors_df)

    def test_required_columns(self):
        self.gu.run_gold_unification()
        gold = pd.read_parquet(str(self.gold_path / "part-00000.parquet"))
        required = {
            "timestamp", "date", "machine_id", "sensor", "sensor_value",
            "defect_type", "defect_count", "sn_id", "has_complaint", "has_service_note",
        }
        assert required.issubset(set(gold.columns))

    def test_has_complaint_flag_correct(self, silver_complaints_df):
        """Rows for MDU-A01 on 2026-04-01 should have has_complaint=True."""
        self.gu.run_gold_unification()
        gold = pd.read_parquet(str(self.gold_path / "part-00000.parquet"))
        rows = gold[(gold["machine_id"] == "MDU-A01") & (gold["date"] == "2026-04-01")]
        assert len(rows) > 0
        assert rows["has_complaint"].all()

    def test_has_service_note_flag_correct(self):
        """MDU-A01 on 2026-04-01 maps to SN-TEST-0001 — flag must be True."""
        self.gu.run_gold_unification()
        gold = pd.read_parquet(str(self.gold_path / "part-00000.parquet"))
        rows = gold[(gold["machine_id"] == "MDU-A01") & (gold["date"] == "2026-04-01")]
        assert rows["has_service_note"].any()

    def test_sn_id_populated_for_matching_row(self):
        self.gu.run_gold_unification()
        gold = pd.read_parquet(str(self.gold_path / "part-00000.parquet"))
        rows = gold[(gold["machine_id"] == "MDU-A01") & (gold["date"] == "2026-04-01")]
        sn_ids = rows["sn_id"].dropna().unique()
        assert "SN-TEST-0001" in sn_ids

    def test_no_complaint_rows_have_false_flag(self, silver_sensors_df):
        """Rows for machines/dates with no complaint should have has_complaint=False."""
        self.gu.run_gold_unification()
        gold = pd.read_parquet(str(self.gold_path / "part-00000.parquet"))
        # CVB-A02 on 2026-03-22 has no complaint in fixture
        rows = gold[(gold["machine_id"] == "CVB-A02") & (gold["date"] == "2026-03-22")]
        if len(rows) > 0:
            assert not rows["has_complaint"].any()

    def test_row_count_returned(self, silver_sensors_df):
        """Gold can have >= sensor rows due to LEFT JOIN fan-out when multiple
        complaints exist for the same (machine, date)."""
        n = self.gu.run_gold_unification()
        assert n >= len(silver_sensors_df)

    def test_empty_silver_returns_zero(self, monkeypatch, tmp_path):
        """If sensor table is missing, function returns 0 gracefully."""
        empty = tmp_path / "empty_sensors"
        empty.mkdir()
        import config.settings as s
        monkeypatch.setattr(s, "SILVER_SENSOR_LOGS", empty)
        import importlib
        import pipelines.gold_unification as gu
        importlib.reload(gu)
        result = gu.run_gold_unification()
        assert result == 0
