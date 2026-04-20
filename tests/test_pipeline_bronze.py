"""
Tests for pipelines/bronze_ingestion.py

Verifies:
  - All three source types are discovered and registered
  - Manifest JSON is written with correct metadata
  - SHA-256 prefix is computed and non-empty
  - Pipeline run is recorded in the audit DB
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.conftest import FIXTURES_DIR


class TestBronzeIngestion:
    @pytest.fixture(autouse=True)
    def patch_settings(self, tmp_bronze, tmp_audit_db, tmp_path, monkeypatch):
        """Redirect all settings paths to the temp directory."""
        import config.settings as s

        monkeypatch.setattr(s, "BRONZE_SERVICE_NOTES", tmp_bronze["service_notes"])
        monkeypatch.setattr(s, "BRONZE_QUALITY_COMPLAINTS", tmp_bronze["quality_complaints"])
        monkeypatch.setattr(s, "BRONZE_SENSOR_LOGS", tmp_bronze["sensor_logs"])
        monkeypatch.setattr(s, "DATA_ROOT", tmp_path)
        monkeypatch.setattr(s, "AUDIT_DB_PATH", tmp_audit_db)

        # Reload the ingestion module so it picks up the new settings
        import importlib
        import pipelines.bronze_ingestion as bi
        importlib.reload(bi)
        self.bi = bi
        self.tmp_path = tmp_path

    def test_service_notes_discovered(self):
        records = self.bi._ingest_service_notes()
        assert len(records) == 1
        assert records[0]["data_type"] == "service_note"

    def test_service_note_sha256_prefix(self):
        records = self.bi._ingest_service_notes()
        assert len(records[0]["sha256_prefix"]) == 16

    def test_complaints_discovered(self):
        records = self.bi._ingest_quality_complaints()
        assert len(records) == 1
        assert records[0]["data_type"] == "quality_complaint"

    def test_complaints_row_count(self):
        records = self.bi._ingest_quality_complaints()
        assert records[0]["row_count"] == 10  # fixture has 10 rows

    def test_sensor_logs_discovered(self):
        records = self.bi._ingest_sensor_logs()
        assert len(records) == 1
        assert records[0]["data_type"] == "sensor_log"

    def test_sensor_record_count(self):
        records = self.bi._ingest_sensor_logs()
        assert records[0]["record_count"] == 27  # fixture has 27 records

    def test_manifest_written(self):
        self.bi.run_bronze_ingestion()
        manifest_path = self.tmp_path / "bronze" / "manifest.json"
        assert manifest_path.exists()

    def test_manifest_structure(self):
        self.bi.run_bronze_ingestion()
        manifest = json.loads((self.tmp_path / "bronze" / "manifest.json").read_text())
        assert "service_notes" in manifest
        assert "quality_complaints" in manifest
        assert "sensor_logs" in manifest
        assert "created_at" in manifest

    def test_manifest_service_note_metadata(self):
        self.bi.run_bronze_ingestion()
        manifest = json.loads((self.tmp_path / "bronze" / "manifest.json").read_text())
        sn = manifest["service_notes"][0]
        assert sn["file_name"] == "SN-TEST-0001.txt"
        assert sn["format"] == "text/plain"
        assert sn["size_bytes"] > 0

    def test_audit_run_recorded(self, monkeypatch):
        import config.settings as s
        import importlib
        import audit.lineage_logger as ll
        importlib.reload(ll)
        self.bi.run_bronze_ingestion()
        history = ll.get_pipeline_history(limit=20)
        bronze_runs = [h for h in history if h["stage"] == "bronze"]
        assert len(bronze_runs) >= 1
