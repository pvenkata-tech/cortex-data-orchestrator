"""
Gold Layer — Business-Ready Unification Pipeline.

Joins the three Silver tables into a single analytical table:
  manufacturing_incidents

This is the primary input for the AI agent's SQL tool and anomaly detection.
The schema is designed for fast root-cause pivots:

  - One row = one sensor reading augmented with quality & maintenance context.
  - LEFT JOINs preserve all sensor readings even when no complaint was filed.
  - A `has_complaint` flag and `has_service_note` flag enable quick filtering.

The table is written as Parquet + Delta log (Gold layer).
"""

from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rich.console import Console
from rich.table import Table

from audit.lineage_logger import PipelineRun
from config.settings import (
    GOLD_INCIDENTS,
    SILVER_QUALITY_COMPLAINTS,
    SILVER_SENSOR_LOGS,
    SILVER_SERVICE_NOTES,
    ensure_directories,
)
from pipelines.silver_refinement import _write_delta_log

console = Console()


def _read_silver(path: Path) -> pd.DataFrame:
    parquet_file = path / "part-00000.parquet"
    if not parquet_file.exists():
        return pd.DataFrame()
    return pd.read_parquet(str(parquet_file))


def run_gold_unification() -> int:
    """
    Merge Silver tables into the Gold incidents table using DuckDB in-memory SQL.
    Returns the number of rows written to Gold.
    """
    ensure_directories()
    console.rule("[bold]Gold Unification Pipeline")

    sensors_df = _read_silver(SILVER_SENSOR_LOGS)
    complaints_df = _read_silver(SILVER_QUALITY_COMPLAINTS)
    notes_df = _read_silver(SILVER_SERVICE_NOTES)

    if sensors_df.empty:
        console.print("[red]  Silver sensor table is empty — run Silver pipeline first.[/]")
        return 0

    # ── DuckDB in-memory joins ────────────────────────────────────────────────
    con = duckdb.connect()
    con.register("sensors", sensors_df)

    if not complaints_df.empty:
        con.register("complaints", complaints_df)
        complaints_join = """
        LEFT JOIN (
            SELECT
                machine_id          AS qc_machine_id,
                date                AS qc_date,
                shift               AS qc_shift,
                defect_type,
                defect_count,
                defect_rate_pct,
                is_above_kpi
            FROM complaints
        ) AS qc
            ON  s.machine_id = qc.qc_machine_id
            AND s.date       = qc.qc_date
        """
        complaint_cols = ",\n       qc.defect_type, qc.defect_count, qc.defect_rate_pct, qc.is_above_kpi"
    else:
        complaints_join = ""
        complaint_cols = ",\n       NULL AS defect_type, NULL AS defect_count, NULL AS defect_rate_pct, NULL AS is_above_kpi"

    if not notes_df.empty:
        con.register("notes", notes_df)
        notes_join = """
        LEFT JOIN (
            SELECT
                machine_id          AS sn_machine_id,
                date                AS sn_date,
                sn_id,
                title               AS service_note_title,
                root_cause_summary,
                risk_level
            FROM notes
        ) AS sn
            ON  s.machine_id = sn.sn_machine_id
            AND s.date       = sn.sn_date
        """
        notes_cols = ",\n       sn.sn_id, sn.service_note_title, sn.root_cause_summary, sn.risk_level"
    else:
        notes_join = ""
        notes_cols = ",\n       NULL AS sn_id, NULL AS service_note_title, NULL AS root_cause_summary, NULL AS risk_level"

    gold_sql = f"""
    SELECT
        s.timestamp,
        s.date,
        s.hour,
        s.plant,
        s.line,
        s.machine_id,
        s.sensor,
        s.value         AS sensor_value,
        (s.value IS NOT NULL)  AS has_reading
        {complaint_cols}
        {notes_cols},
        CASE WHEN qc.defect_count IS NOT NULL THEN TRUE ELSE FALSE END AS has_complaint,
        CASE WHEN sn.sn_id       IS NOT NULL THEN TRUE ELSE FALSE END AS has_service_note
    FROM sensors AS s
    {complaints_join}
    {notes_join}
    ORDER BY s.machine_id, s.timestamp
    """

    gold_df = con.execute(gold_sql).df()
    gold_df["unified_at"] = datetime.now(timezone.utc).isoformat()

    with PipelineRun(
        pipeline_name="gold_unification",
        stage="gold",
        input_path=str(SILVER_SENSOR_LOGS),
        output_path=str(GOLD_INCIDENTS),
        metadata={"rows": len(gold_df)},
    ) as run:
        GOLD_INCIDENTS.mkdir(parents=True, exist_ok=True)
        out_path = GOLD_INCIDENTS / "part-00000.parquet"
        pq.write_table(
            pa.Table.from_pandas(gold_df, preserve_index=False), str(out_path)
        )
        _write_delta_log(GOLD_INCIDENTS, version=0, num_rows=len(gold_df), schema=list(gold_df.columns))
        run.rows_processed = len(gold_df)

    _print_summary(gold_df)
    return len(gold_df)


def _print_summary(df: pd.DataFrame) -> None:
    t = Table(title="Gold Table: manufacturing_incidents", show_header=True)
    t.add_column("Metric", style="bold")
    t.add_column("Value")
    t.add_row("Total rows", str(len(df)))
    t.add_row("Machines covered", str(df["machine_id"].nunique()))
    t.add_row("Date range", f"{df['date'].min()} -> {df['date'].max()}")
    t.add_row(
        "Rows with quality complaint",
        str(int(df["has_complaint"].sum())),
    )
    t.add_row(
        "Rows with service note",
        str(int(df["has_service_note"].sum())),
    )
    t.add_row("Columns", str(len(df.columns)))
    console.print(t)
    console.print(f"\n  [bold green]Gold table written to:[/] {GOLD_INCIDENTS}\n")


if __name__ == "__main__":
    run_gold_unification()
