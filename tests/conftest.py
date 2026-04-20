"""
Shared pytest fixtures and helpers for the Autonomous Quality & Reliability Agent test suite.

Design principles:
  - Every test that writes files uses a tmp_path-scoped directory so tests
    never pollute the real data/ folder or each other.
  - Claude API calls are mocked by default.  The real API is only exercised
    in tests marked @pytest.mark.integration (skipped in CI unless the env
    var ANTHROPIC_API_KEY is set).
  - Gold/Silver Parquet tables needed by tool tests are built from the fixture
    CSVs/JSONs rather than from a live pipeline run.
"""

import json
import os
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

# ── Paths ──────────────────────────────────────────────────────────────────────
FIXTURES_DIR = Path(__file__).parent / "fixtures"

SAMPLE_SERVICE_NOTE = FIXTURES_DIR / "sample_service_note.txt"
SAMPLE_COMPLAINTS_CSV = FIXTURES_DIR / "sample_complaints.csv"
SAMPLE_SENSOR_JSON = FIXTURES_DIR / "sample_sensor_logs.json"

# ── Parsed service note (what Claude would return) ────────────────────────────
MOCK_CLAUDE_PARSED_NOTE = {
    "sn_id": "SN-TEST-0001",
    "date": "2026-04-01",
    "plant": "Plant 4",
    "line": "Line-A",
    "machine_id": "MDU-A01",
    "technician_name": "J. Rivera",
    "technician_id": "JR-4471",
    "title": "Motor Drive Unit Overheating — Preventive Inspection",
    "root_cause_summary": (
        "Cooling fan belt worn reducing RPM by 16%, thermal paste degraded on "
        "heatsink, and 30% duct blockage from swarf accumulation combined to "
        "cause motor winding temperature to reach 92°C (alarm threshold 85°C)."
    ),
    "actions_taken": [
        "Replaced cooling fan CF-7",
        "Re-applied thermal compound",
        "Cleared duct and fitted swarf guard",
        "30-minute run-in at 60% load — PASS",
    ],
    "parts_replaced": ["FN-2200-A", "TC-5026", "SG-003"],
    "defect_types_mentioned": ["Surface Finish"],
    "risk_level": "Medium",
    "quality_impact": (
        "Overheating directly correlated with surface-finish defects observed "
        "on 2026-03-29 and 2026-03-30."
    ),
}


# ── Directory fixtures ─────────────────────────────────────────────────────────
@pytest.fixture()
def tmp_bronze(tmp_path: Path) -> dict[str, Path]:
    """Isolated Bronze directories pre-populated with fixture files."""
    bronze = tmp_path / "bronze"
    sn_dir = bronze / "service_notes"
    qc_dir = bronze / "quality_complaints"
    sl_dir = bronze / "sensor_logs"
    for d in [sn_dir, qc_dir, sl_dir]:
        d.mkdir(parents=True)

    shutil.copy(SAMPLE_SERVICE_NOTE, sn_dir / "SN-TEST-0001.txt")
    shutil.copy(SAMPLE_COMPLAINTS_CSV, qc_dir / "sample_complaints.csv")
    shutil.copy(SAMPLE_SENSOR_JSON, sl_dir / "sample_sensor_logs.json")

    return {"root": bronze, "service_notes": sn_dir, "quality_complaints": qc_dir, "sensor_logs": sl_dir}


@pytest.fixture()
def tmp_silver(tmp_path: Path) -> dict[str, Path]:
    """Isolated Silver directories."""
    silver = tmp_path / "silver"
    dirs = {
        "root": silver,
        "service_notes": silver / "service_notes_parsed",
        "quality_complaints": silver / "quality_complaints_clean",
        "sensor_logs": silver / "sensor_logs_clean",
    }
    for d in dirs.values():
        d.mkdir(parents=True)
    return dirs


@pytest.fixture()
def tmp_gold(tmp_path: Path) -> Path:
    """Isolated Gold directory."""
    gold = tmp_path / "gold" / "manufacturing_incidents"
    gold.mkdir(parents=True)
    return gold


@pytest.fixture()
def tmp_vector_store(tmp_path: Path) -> Path:
    """Isolated ChromaDB directory."""
    vs = tmp_path / "vector_store"
    vs.mkdir(parents=True)
    return vs


@pytest.fixture()
def tmp_audit_db(tmp_path: Path) -> Path:
    """Isolated SQLite audit DB path."""
    db_dir = tmp_path / "audit"
    db_dir.mkdir(parents=True)
    return db_dir / "lineage.db"


# ── Silver Parquet helpers ─────────────────────────────────────────────────────
def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), str(path / "part-00000.parquet"))


@pytest.fixture()
def silver_service_notes_df() -> pd.DataFrame:
    """Minimal Silver service notes DataFrame (1 row)."""
    return pd.DataFrame([
        {
            "sn_id": "SN-TEST-0001",
            "date": "2026-04-01",
            "plant": "Plant 4",
            "line": "Line-A",
            "machine_id": "MDU-A01",
            "technician_name": "J. Rivera",
            "technician_id": "JR-4471",
            "title": "Motor Drive Unit Overheating",
            "root_cause_summary": "Cooling fan belt worn; thermal paste degraded; duct blocked.",
            "actions_taken": "Replaced fan CF-7 | Re-applied thermal compound | Cleared duct",
            "parts_replaced": "FN-2200-A | TC-5026 | SG-003",
            "defect_types_mentioned": "Surface Finish",
            "risk_level": "Medium",
            "quality_impact": "Correlated with surface-finish defects on 2026-03-29/30.",
            "source_file": "SN-TEST-0001.txt",
            "processed_at": "2026-04-20T00:00:00+00:00",
        }
    ])


@pytest.fixture()
def silver_complaints_df() -> pd.DataFrame:
    """Minimal Silver quality complaints DataFrame."""
    df = pd.read_csv(SAMPLE_COMPLAINTS_CSV)
    df["defect_rate_pct"] = (df["defect_count"] / df["total_inspected"] * 100).round(2)
    df["is_above_kpi"] = df["defect_rate_pct"] > 3.0
    df["notes"] = df["notes"].fillna("").astype(str)
    df["processed_at"] = "2026-04-20T00:00:00+00:00"
    return df


@pytest.fixture()
def silver_sensors_df() -> pd.DataFrame:
    """Minimal Silver sensor logs DataFrame."""
    data = json.loads(SAMPLE_SENSOR_JSON.read_text())
    df = pd.DataFrame(data)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["date"] = df["timestamp"].dt.date.astype(str)
    df["hour"] = df["timestamp"].dt.hour
    df["processed_at"] = "2026-04-20T00:00:00+00:00"
    return df


@pytest.fixture()
def gold_parquet(tmp_gold: Path, silver_sensors_df, silver_complaints_df, silver_service_notes_df) -> Path:
    """
    Pre-built Gold Parquet file in a temp directory — used by SQL and anomaly tool tests
    without needing a full pipeline run.
    """
    import duckdb

    con = duckdb.connect()
    con.register("sensors", silver_sensors_df)
    con.register("complaints", silver_complaints_df)
    con.register("notes", silver_service_notes_df)

    gold_df = con.execute("""
        SELECT
            s.timestamp,
            s.date,
            s.hour,
            s.plant,
            s.line,
            s.machine_id,
            s.sensor,
            s.value        AS sensor_value,
            TRUE           AS has_reading,
            qc.defect_type,
            qc.defect_count,
            qc.defect_rate_pct,
            qc.is_above_kpi,
            sn.sn_id,
            sn.title       AS service_note_title,
            sn.root_cause_summary,
            sn.risk_level,
            (qc.defect_count IS NOT NULL) AS has_complaint,
            (sn.sn_id IS NOT NULL)        AS has_service_note
        FROM sensors AS s
        LEFT JOIN (
            SELECT machine_id AS qc_machine_id, date AS qc_date,
                   defect_type, defect_count, defect_rate_pct, is_above_kpi
            FROM complaints
        ) AS qc ON s.machine_id = qc.qc_machine_id AND s.date = qc.qc_date
        LEFT JOIN (
            SELECT machine_id AS sn_machine_id, date AS sn_date,
                   sn_id, title, root_cause_summary, risk_level
            FROM notes
        ) AS sn ON s.machine_id = sn.sn_machine_id AND s.date = sn.sn_date
        ORDER BY s.machine_id, s.timestamp
    """).df()

    pq.write_table(pa.Table.from_pandas(gold_df, preserve_index=False),
                   str(tmp_gold / "part-00000.parquet"))
    return tmp_gold / "part-00000.parquet"


# ── Claude mock helper ─────────────────────────────────────────────────────────
@pytest.fixture()
def mock_claude_client():
    """Return a MagicMock that mimics anthropic.Anthropic with a pre-canned response."""
    mock_content = MagicMock()
    mock_content.text = json.dumps(MOCK_CLAUDE_PARSED_NOTE)

    mock_message = MagicMock()
    mock_message.content = [mock_content]

    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_message
    return mock_client


# ── Integration marker ─────────────────────────────────────────────────────────
def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: marks tests that call the real Anthropic API (skipped unless ANTHROPIC_API_KEY is set)",
    )


def pytest_collection_modifyitems(config, items):
    if not os.getenv("ANTHROPIC_API_KEY"):
        skip_integration = pytest.mark.skip(reason="ANTHROPIC_API_KEY not set — skipping integration tests")
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(skip_integration)
