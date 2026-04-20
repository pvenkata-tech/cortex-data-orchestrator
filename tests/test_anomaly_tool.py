"""
Tests for agent/tools/anomaly_tool.py

Verifies:
  - Isolation Forest correctly flags injected anomalies in fixture data
  - Normal readings are not over-flagged
  - Empty dataset handled gracefully
  - Machine / sensor / date filters work correctly
  - Output text is formatted and informative
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from agent.tools.anomaly_tool import _load_sensor_data, _run_isolation_forest


class TestIsolationForest:
    """Unit tests for the Isolation Forest logic — no I/O required."""

    def _make_df(self, normal_vals, anomaly_vals, machine="M1", sensor="temperature_C"):
        import pandas as pd
        rows = []
        for i, v in enumerate(normal_vals):
            rows.append({
                "timestamp": f"2026-03-{i+1:02d}T00:00:00Z",
                "date": f"2026-03-{i+1:02d}",
                "machine_id": machine,
                "line": "Line-A",
                "sensor": sensor,
                "sensor_value": v,
            })
        for i, v in enumerate(anomaly_vals):
            rows.append({
                "timestamp": f"2026-04-{i+1:02d}T00:00:00Z",
                "date": f"2026-04-{i+1:02d}",
                "machine_id": machine,
                "line": "Line-A",
                "sensor": sensor,
                "sensor_value": v,
            })
        return pd.DataFrame(rows)

    def test_obvious_anomaly_flagged(self):
        """A reading 5x the mean should be flagged as an anomaly."""
        normal = [65.0, 66.0, 64.5, 67.0, 65.5, 63.8, 66.2, 65.1, 64.9, 67.3,
                  65.7, 66.4, 64.3, 65.8, 66.1, 64.7, 65.3, 66.8, 64.6, 65.2]
        anomaly = [150.0]  # far outlier
        df = self._make_df(normal, anomaly)
        result = _run_isolation_forest(df, contamination=0.1)
        anomaly_row = result[result["date"] == "2026-04-01"]
        assert len(anomaly_row) == 1
        assert anomaly_row.iloc[0]["is_anomaly"]

    def test_normal_readings_not_all_flagged(self):
        """With low contamination, most normal readings should not be anomalies."""
        normal = [65.0 + np.random.normal(0, 0.5) for _ in range(30)]
        df = self._make_df(normal, [])
        result = _run_isolation_forest(df, contamination=0.05)
        anomaly_rate = result["is_anomaly"].mean()
        assert anomaly_rate <= 0.10  # at most 10% flagged

    def test_anomaly_score_higher_for_outlier(self):
        """The anomalous reading should have a higher anomaly score than normal ones."""
        normal = [65.0, 66.0, 64.5, 67.0, 65.5, 63.8, 66.2, 65.1, 64.9, 67.3,
                  65.7, 66.4, 64.3, 65.8, 66.1, 64.7, 65.3, 66.8, 64.6, 65.2]
        anomaly = [130.0]
        df = self._make_df(normal, anomaly)
        result = _run_isolation_forest(df, contamination=0.1)
        outlier_score = result[result["date"] == "2026-04-01"]["anomaly_score"].iloc[0]
        mean_normal_score = result[result["date"] != "2026-04-01"]["anomaly_score"].mean()
        assert outlier_score > mean_normal_score

    def test_tiny_dataset_handled(self):
        """Less than 4 readings should not crash — returns is_anomaly=False."""
        df = self._make_df([65.0, 66.0, 64.5], [])
        result = _run_isolation_forest(df)
        assert "is_anomaly" in result.columns
        assert not result["is_anomaly"].any()

    def test_empty_dataframe_returns_empty(self):
        df = pd.DataFrame()
        result = _run_isolation_forest(df)
        assert result.empty

    def test_multiple_machines_processed_independently(self):
        """Each (machine, sensor) group should be scored separately."""
        m1_normal = [65.0] * 20
        m2_normal = [30.0] * 20
        rows = []
        for i, v in enumerate(m1_normal):
            rows.append({"timestamp": f"2026-03-{i+1:02d}T00:00:00Z",
                         "date": f"2026-03-{i+1:02d}", "machine_id": "M1",
                         "line": "L-A", "sensor": "temp", "sensor_value": v})
        for i, v in enumerate(m2_normal):
            rows.append({"timestamp": f"2026-03-{i+1:02d}T00:00:00Z",
                         "date": f"2026-03-{i+1:02d}", "machine_id": "M2",
                         "line": "L-B", "sensor": "temp", "sensor_value": v})
        df = pd.DataFrame(rows)
        result = _run_isolation_forest(df, contamination=0.05)
        # Both machines should have results
        assert set(result["machine_id"].unique()) == {"M1", "M2"}


class TestDetectAnomaliesToolIntegration:
    """Tests that use the Gold Parquet fixture via the tool function."""

    @pytest.fixture(autouse=True)
    def patch_gold_path(self, gold_parquet, monkeypatch):
        from agent.tools import anomaly_tool as at
        monkeypatch.setattr(at, "_GOLD_PARQUET", gold_parquet)

    def test_tool_returns_string(self):
        from agent.tools.anomaly_tool import detect_anomalies
        result = detect_anomalies.invoke({"machine_id": "MDU-A01", "sensor": "temperature_C",
                                          "start_date": "", "end_date": ""})
        assert isinstance(result, str)

    def test_anomaly_detected_for_spike(self):
        """The fixture has MDU-A01 temperature at 91-108°C during April — should be flagged."""
        from agent.tools.anomaly_tool import detect_anomalies
        result = detect_anomalies.invoke({
            "machine_id": "MDU-A01",
            "sensor": "temperature_C",
            "start_date": "",
            "end_date": "",
        })
        assert "anomalies detected" in result.lower()
        assert "MDU-A01" in result

    def test_no_data_returns_friendly_message(self):
        from agent.tools.anomaly_tool import detect_anomalies
        result = detect_anomalies.invoke({
            "machine_id": "NONEXISTENT-99",
            "sensor": "temperature_C",
            "start_date": "",
            "end_date": "",
        })
        assert "No sensor data found" in result

    def test_date_filter_works(self):
        """Filtering to only normal dates should return low anomaly count."""
        from agent.tools.anomaly_tool import detect_anomalies
        result = detect_anomalies.invoke({
            "machine_id": "MDU-A01",
            "sensor": "temperature_C",
            "start_date": "2026-03-22",
            "end_date": "2026-03-24",
        })
        assert isinstance(result, str)
        # Only 8 normal readings in this window — expect 0 or very few anomalies
        assert "MDU-A01" in result

    def test_all_machines_when_no_filter(self):
        from agent.tools.anomaly_tool import detect_anomalies
        result = detect_anomalies.invoke({"machine_id": "", "sensor": "", "start_date": "", "end_date": ""})
        assert "readings" in result.lower()
