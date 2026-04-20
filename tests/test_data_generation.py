"""
Tests for data/seeds/generate_data.py

Verifies that the synthetic data generator produces:
  - Correct file counts and formats
  - Realistic value ranges and anomaly injections
  - All required columns and schema constraints
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from data.seeds.generate_data import (
    ANOMALY_INJECTIONS,
    MACHINES,
    SERVICE_NOTE_TEMPLATES,
    generate_quality_complaints,
    generate_sensor_logs,
    generate_service_notes,
)


class TestServiceNoteGeneration:
    def test_correct_file_count(self, tmp_path):
        out = tmp_path / "service_notes"
        generate_service_notes(out)
        txt_files = list(out.glob("*.txt"))
        assert len(txt_files) == len(SERVICE_NOTE_TEMPLATES)

    def test_file_naming_matches_sn_id(self, tmp_path):
        out = tmp_path / "service_notes"
        generate_service_notes(out)
        names = {f.stem for f in out.glob("*.txt")}
        expected = {t["sn_id"] for t in SERVICE_NOTE_TEMPLATES}
        assert names == expected

    def test_files_contain_required_sections(self, tmp_path):
        out = tmp_path / "service_notes"
        generate_service_notes(out)
        for f in out.glob("*.txt"):
            content = f.read_text(encoding="utf-8")
            assert "SERVICE NOTE:" in content
            assert "Machine ID" in content
            assert "SIGNATURE:" in content

    def test_files_are_nonempty(self, tmp_path):
        out = tmp_path / "service_notes"
        generate_service_notes(out)
        for f in out.glob("*.txt"):
            assert f.stat().st_size > 100, f"{f.name} appears too short"


class TestQualityComplaintsGeneration:
    @pytest.fixture(autouse=True)
    def generate(self, tmp_path):
        out = tmp_path / "qc"
        generate_quality_complaints(out)
        self.csv_file = next(out.glob("*.csv"))
        self.df = pd.read_csv(self.csv_file)

    def test_csv_created(self):
        assert self.csv_file.exists()

    def test_required_columns(self):
        required = {
            "complaint_id", "date", "shift", "plant", "line",
            "machine_id", "defect_type", "defect_count", "total_inspected",
            "inspector", "notes",
        }
        assert required.issubset(set(self.df.columns))

    def test_shift_values(self):
        assert set(self.df["shift"].unique()) == {"Day", "Night"}

    def test_all_machines_appear(self):
        all_machines = {m for ms in MACHINES.values() for m in ms}
        generated_machines = set(self.df["machine_id"].unique())
        assert all_machines == generated_machines

    def test_defect_count_positive(self):
        assert (self.df["defect_count"] > 0).all()

    def test_total_inspected_range(self):
        assert self.df["total_inspected"].between(100, 600).all()

    def test_anomaly_windows_produce_elevated_defects(self):
        """Line-A should show elevated defect counts during the injected spike window."""
        line_a_spike = self.df[
            (self.df["line"] == "Line-A") &
            (self.df["date"] >= "2026-03-31") &
            (self.df["date"] <= "2026-04-12")
        ]
        line_a_normal = self.df[
            (self.df["line"] == "Line-A") &
            (self.df["date"] < "2026-03-31")
        ]
        assert line_a_spike["defect_count"].mean() > line_a_normal["defect_count"].mean()

    def test_30_days_of_data(self):
        dates = pd.to_datetime(self.df["date"]).dt.date.unique()
        assert len(dates) == 30


class TestSensorLogGeneration:
    @pytest.fixture(autouse=True)
    def generate(self, tmp_path):
        out = tmp_path / "sl"
        generate_sensor_logs(out)
        self.json_file = next(out.glob("*.json"))
        self.records = json.loads(self.json_file.read_text())

    def test_json_created(self):
        assert self.json_file.exists()

    def test_required_fields(self):
        required = {"timestamp", "machine_id", "line", "plant", "sensor", "value"}
        for r in self.records[:10]:
            assert required.issubset(set(r.keys()))

    def test_values_non_negative(self):
        assert all(r["value"] >= 0 for r in self.records)

    def test_four_readings_per_day_per_sensor(self):
        """Each (machine, sensor) pair should have 4 readings per day (0, 6, 12, 18h)."""
        import pandas as pd
        df = pd.DataFrame(self.records)
        df["ts"] = pd.to_datetime(df["timestamp"])
        df["date"] = df["ts"].dt.date.astype(str)
        counts = df.groupby(["machine_id", "sensor", "date"]).size()
        assert (counts == 4).all(), "Expected exactly 4 readings per (machine, sensor, day)"

    def test_anomaly_injection_temperature_spike(self):
        """MDU-A01 temperature should spike during the injected window (day offset 9-12)."""
        df = pd.DataFrame(self.records)
        df["ts"] = pd.to_datetime(df["timestamp"])
        df["date"] = df["ts"].dt.date.astype(str)
        spike = df[
            (df["machine_id"] == "MDU-A01") &
            (df["sensor"] == "temperature_C") &
            (df["date"] >= "2026-03-31") &
            (df["date"] <= "2026-04-03")
        ]
        normal = df[
            (df["machine_id"] == "MDU-A01") &
            (df["sensor"] == "temperature_C") &
            (df["date"] < "2026-03-31")
        ]
        assert spike["value"].mean() > normal["value"].mean() * 1.2

    def test_anomaly_injection_coolant_pressure_drop(self):
        """MDU-B01 coolant_pressure_bar should drop during the injected window."""
        df = pd.DataFrame(self.records)
        df["ts"] = pd.to_datetime(df["timestamp"])
        df["date"] = df["ts"].dt.date.astype(str)
        drop = df[
            (df["machine_id"] == "MDU-B01") &
            (df["sensor"] == "coolant_pressure_bar") &
            (df["date"] >= "2026-04-12") &
            (df["date"] <= "2026-04-13")
        ]
        normal = df[
            (df["machine_id"] == "MDU-B01") &
            (df["sensor"] == "coolant_pressure_bar") &
            (df["date"] < "2026-04-08")
        ]
        if not drop.empty and not normal.empty:
            assert drop["value"].mean() < normal["value"].mean()

    def test_all_machines_present(self):
        all_machines = {m for ms in MACHINES.values() for m in ms}
        generated = {r["machine_id"] for r in self.records}
        assert all_machines == generated
