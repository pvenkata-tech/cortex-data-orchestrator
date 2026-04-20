"""
Tests for agent/tools/sql_tool.py

The NL->SQL translation step (calls Claude) is mocked in unit tests.
The DuckDB execution layer is tested with the Gold Parquet fixture.

Verifies:
  - SQL execution against a real Parquet file returns correct rows
  - Filters (machine_id, date, sensor) produce expected subsets
  - Empty result handled gracefully
  - Error handling for bad SQL
  - Tool docstring and name are intact (LangChain compatibility)
"""

from pathlib import Path
from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

from agent.tools.sql_tool import _execute_sql, query_delta_lake


class TestExecuteSQL:
    """Unit tests for the DuckDB execution layer."""

    @pytest.fixture(autouse=True)
    def patch_gold_path(self, gold_parquet, monkeypatch):
        from agent.tools import sql_tool as st
        monkeypatch.setattr(st, "_GOLD_PARQUET", gold_parquet)

    def test_select_all_returns_rows(self):
        df = _execute_sql("SELECT * FROM manufacturing_incidents LIMIT 5")
        assert len(df) == 5

    def test_filter_by_machine(self):
        df = _execute_sql(
            "SELECT * FROM manufacturing_incidents WHERE machine_id = 'MDU-A01'"
        )
        assert (df["machine_id"] == "MDU-A01").all()
        assert len(df) > 0

    def test_filter_by_date(self):
        df = _execute_sql(
            "SELECT * FROM manufacturing_incidents WHERE date = '2026-04-01'"
        )
        assert (df["date"] == "2026-04-01").all()
        assert len(df) > 0

    def test_aggregate_defect_count(self):
        df = _execute_sql(
            "SELECT machine_id, SUM(defect_count) AS total "
            "FROM manufacturing_incidents "
            "WHERE machine_id = 'MDU-A01' "
            "GROUP BY machine_id"
        )
        assert len(df) == 1
        assert df.iloc[0]["total"] > 0

    def test_empty_result_returns_empty_df(self):
        df = _execute_sql(
            "SELECT * FROM manufacturing_incidents WHERE machine_id = 'DOES-NOT-EXIST'"
        )
        assert df.empty

    def test_bad_sql_raises(self):
        with pytest.raises(Exception):
            _execute_sql("SELECT * FROM nonexistent_table_xyz")

    def test_missing_gold_file_raises(self, tmp_path, monkeypatch):
        from agent.tools import sql_tool as st
        monkeypatch.setattr(st, "_GOLD_PARQUET", tmp_path / "missing.parquet")
        with pytest.raises(FileNotFoundError):
            _execute_sql("SELECT 1")

    def test_columns_present(self):
        df = _execute_sql("SELECT * FROM manufacturing_incidents LIMIT 1")
        assert "machine_id" in df.columns
        assert "sensor_value" in df.columns
        assert "date" in df.columns


class TestQueryDeltaLakeTool:
    """Tests for the full tool including NL->SQL->Execute pipeline."""

    @pytest.fixture(autouse=True)
    def patch_gold_path(self, gold_parquet, monkeypatch):
        from agent.tools import sql_tool as st
        monkeypatch.setattr(st, "_GOLD_PARQUET", gold_parquet)

    def test_tool_name_correct(self):
        assert query_delta_lake.name == "query_delta_lake"

    def test_tool_has_description(self):
        assert len(query_delta_lake.description) > 20

    def test_tool_returns_string_with_mocked_sql(self):
        """Mock Claude to return a valid SQL string and verify tool output."""
        mock_sql = "SELECT * FROM manufacturing_incidents WHERE machine_id = 'MDU-A01' LIMIT 3"
        with patch("agent.tools.sql_tool._translate_to_sql", return_value=mock_sql):
            result = query_delta_lake.invoke({"question": "Show me MDU-A01 readings"})
        assert isinstance(result, str)
        assert "MDU-A01" in result

    def test_tool_shows_sql_in_output(self):
        mock_sql = "SELECT * FROM manufacturing_incidents LIMIT 2"
        with patch("agent.tools.sql_tool._translate_to_sql", return_value=mock_sql):
            result = query_delta_lake.invoke({"question": "any question"})
        assert "SELECT" in result

    def test_tool_reports_row_count(self):
        mock_sql = "SELECT * FROM manufacturing_incidents LIMIT 5"
        with patch("agent.tools.sql_tool._translate_to_sql", return_value=mock_sql):
            result = query_delta_lake.invoke({"question": "any question"})
        assert "5 rows" in result

    def test_tool_handles_empty_result(self):
        mock_sql = "SELECT * FROM manufacturing_incidents WHERE machine_id = 'NO-MACHINE'"
        with patch("agent.tools.sql_tool._translate_to_sql", return_value=mock_sql):
            result = query_delta_lake.invoke({"question": "does not exist"})
        assert "no results" in result.lower()

    def test_tool_handles_bad_sql_gracefully(self):
        with patch("agent.tools.sql_tool._translate_to_sql", return_value="INVALID SQL !!!"):
            result = query_delta_lake.invoke({"question": "broken query"})
        assert "error" in result.lower()

    @pytest.mark.integration
    def test_real_nl_to_sql_translation(self):
        """Calls real Claude for NL->SQL — only runs when ANTHROPIC_API_KEY is set."""
        result = query_delta_lake.invoke({
            "question": "How many total defects occurred on machine MDU-A01?"
        })
        assert isinstance(result, str)
        assert "MDU-A01" in result
