"""
Silver Layer — Data Refinement Pipeline.

Transforms Bronze raw assets into clean, structured, queryable Parquet tables
that simulate a Delta Lake Silver layer.  The "AI twist" lives here:

  1. Service Notes (text)  -> Claude 3.5 Sonnet extracts structured JSON via
     Chain-of-Thought prompting — this is "schema-on-read" applied to
     unstructured maintenance documents.

  2. Quality Complaints (CSV)  -> Pandas cleans, validates, and enriches
     (defect_rate column derived, dates normalised to UTC).

  3. Sensor Logs (JSON)  -> Pandas pivots the long-format telemetry, deduplicates,
     and writes columnar Parquet.

Each output table is accompanied by a _delta_log/ directory that contains a
simple transaction log entry (mimicking real Delta Lake versioning).
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anthropic
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from audit.lineage_logger import PipelineRun
from core.retry import with_anthropic_retry
from config.settings import (
    ANTHROPIC_API_KEY,
    BRONZE_QUALITY_COMPLAINTS,
    BRONZE_SENSOR_LOGS,
    BRONZE_SERVICE_NOTES,
    CLAUDE_MODEL,
    SILVER_QUALITY_COMPLAINTS,
    SILVER_SENSOR_LOGS,
    SILVER_SERVICE_NOTES,
    ensure_directories,
)

console = Console()


# ── Delta-log helper (minimal transaction log) ────────────────────────────────
def _write_delta_log(table_path: Path, version: int, num_rows: int, schema: list[str]) -> None:
    """Write a Delta-compatible transaction log entry."""
    log_dir = table_path / "_delta_log"
    log_dir.mkdir(parents=True, exist_ok=True)
    entry = {
        "commitInfo": {
            "timestamp": int(time.time() * 1000),
            "operation": "WRITE",
            "operationParameters": {"mode": "Overwrite"},
        },
        "add": {
            "path": "part-00000.parquet",
            "size": (table_path / "part-00000.parquet").stat().st_size,
            "modificationTime": int(time.time() * 1000),
            "dataChange": True,
            "stats": json.dumps({"numRecords": num_rows, "numFiles": 1}),
        },
        "metaData": {
            "schemaString": json.dumps({"fields": schema}),
            "format": {"provider": "parquet"},
        },
    }
    log_file = log_dir / f"{version:020d}.json"
    log_file.write_text(json.dumps(entry, indent=2), encoding="utf-8")


def _write_parquet(df: pd.DataFrame, table_path: Path) -> None:
    table_path.mkdir(parents=True, exist_ok=True)
    out = table_path / "part-00000.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), str(out))
    _write_delta_log(table_path, version=0, num_rows=len(df), schema=list(df.columns))


# ── 1. Silver: Service Notes via Claude ───────────────────────────────────────
SERVICE_NOTE_EXTRACTION_PROMPT = """\
You are a manufacturing-quality data engineer.  You will be given a raw service
note (plain text, OCR'd from a PDF).  Your task is to extract structured
information and return it as a JSON object — no markdown fences, just raw JSON.

Required fields:
{
  "sn_id":           string,   // Service note identifier, e.g. "SN-2026-0401-001"
  "date":            string,   // ISO-8601 date
  "plant":           string,
  "line":            string,
  "machine_id":      string,
  "technician_name": string,
  "technician_id":   string,
  "title":           string,
  "root_cause_summary": string,  // 1-3 sentence summary of findings / root cause
  "actions_taken":   [string],   // list of corrective actions
  "parts_replaced":  [string],   // part numbers or descriptions, empty list if none
  "defect_types_mentioned": [string],  // quality defect types referenced
  "risk_level":      string,     // Low | Medium | High | Critical
  "quality_impact":  string      // brief description of quality/production impact
}

Think step-by-step before producing the JSON:
1. Identify the header fields (date, plant, machine, technician).
2. Scan the FINDINGS section for root cause indicators.
3. Scan ACTIONS TAKEN for corrective actions.
4. Look for any quality metrics or defect counts.
5. Assess risk level based on severity language.
Then output the JSON object.
"""


@with_anthropic_retry
def _parse_service_note_with_claude(text: str, client: anthropic.Anthropic) -> dict[str, Any]:
    """Use Claude to perform schema-on-read extraction from raw service note text."""
    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": f"{SERVICE_NOTE_EXTRACTION_PROMPT}\n\n---\n\n{text}",
            }
        ],
    )
    raw = message.content[0].text.strip()
    # Claude may sometimes add backtick fences — strip them defensively
    if raw.startswith("```"):
        raw = "\n".join(raw.split("\n")[1:])
    if raw.endswith("```"):
        raw = "\n".join(raw.split("\n")[:-1])
    return json.loads(raw)


def process_service_notes(client: anthropic.Anthropic) -> int:
    """Parse all bronze service notes via Claude -> Silver Parquet."""
    txt_files = sorted(BRONZE_SERVICE_NOTES.glob("*.txt"))
    if not txt_files:
        console.print("[yellow]  No service note files found in bronze layer.[/]")
        return 0

    rows = []
    with Progress(
        SpinnerColumn(spinner_name="line"),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task(
            f"  [silver] Parsing {len(txt_files)} service notes via Claude...",
            total=len(txt_files),
        )
        for txt_file in txt_files:
            text = txt_file.read_text(encoding="utf-8")
            try:
                parsed = _parse_service_note_with_claude(text, client)
                parsed["source_file"] = txt_file.name
                parsed["processed_at"] = datetime.now(timezone.utc).isoformat()
                rows.append(parsed)
            except (json.JSONDecodeError, KeyError) as e:
                console.print(f"[red]  Warning: failed to parse {txt_file.name}: {e}[/]")
            progress.advance(task)

    if not rows:
        return 0

    # Normalise list columns to pipe-delimited strings for Parquet compatibility
    list_cols = ["actions_taken", "parts_replaced", "defect_types_mentioned"]
    df = pd.DataFrame(rows)
    for col in list_cols:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda v: " | ".join(v) if isinstance(v, list) else str(v)
            )

    with PipelineRun(
        pipeline_name="silver_service_notes",
        stage="silver",
        input_path=str(BRONZE_SERVICE_NOTES),
        output_path=str(SILVER_SERVICE_NOTES),
    ) as run:
        _write_parquet(df, SILVER_SERVICE_NOTES)
        run.rows_processed = len(df)

    console.print(
        f"  [silver] Service notes -> {len(df)} structured rows written to {SILVER_SERVICE_NOTES}"
    )
    return len(df)


# ── 2. Silver: Quality Complaints ─────────────────────────────────────────────
def process_quality_complaints() -> int:
    csv_files = sorted(BRONZE_QUALITY_COMPLAINTS.glob("*.csv"))
    if not csv_files:
        console.print("[yellow]  No CSV complaint files found.[/]")
        return 0

    frames = [pd.read_csv(f) for f in csv_files]
    df = pd.concat(frames, ignore_index=True)

    # Clean & enrich
    df["date"] = pd.to_datetime(df["date"]).dt.date.astype(str)
    df["defect_rate_pct"] = (df["defect_count"] / df["total_inspected"] * 100).round(2)
    df["is_above_kpi"] = df["defect_rate_pct"] > 3.0  # 3% KPI threshold
    df["notes"] = df["notes"].fillna("").astype(str)
    df = df.sort_values(["date", "line", "shift"]).reset_index(drop=True)
    df["processed_at"] = datetime.now(timezone.utc).isoformat()

    with PipelineRun(
        pipeline_name="silver_quality_complaints",
        stage="silver",
        input_path=str(BRONZE_QUALITY_COMPLAINTS),
        output_path=str(SILVER_QUALITY_COMPLAINTS),
    ) as run:
        _write_parquet(df, SILVER_QUALITY_COMPLAINTS)
        run.rows_processed = len(df)

    console.print(
        f"  [silver] Quality complaints -> {len(df)} rows written to {SILVER_QUALITY_COMPLAINTS}"
    )
    return len(df)


# ── 3. Silver: Sensor Logs ────────────────────────────────────────────────────
def process_sensor_logs() -> int:
    json_files = sorted(BRONZE_SENSOR_LOGS.glob("*.json"))
    if not json_files:
        console.print("[yellow]  No JSON sensor log files found.[/]")
        return 0

    frames = []
    for jf in json_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        frames.append(pd.DataFrame(data))

    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["date"] = df["timestamp"].dt.date.astype(str)
    df["hour"] = df["timestamp"].dt.hour
    df = df.drop_duplicates(subset=["timestamp", "machine_id", "sensor"])
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    df["processed_at"] = datetime.now(timezone.utc).isoformat()

    # Persist full long-format sensor table
    with PipelineRun(
        pipeline_name="silver_sensor_logs",
        stage="silver",
        input_path=str(BRONZE_SENSOR_LOGS),
        output_path=str(SILVER_SENSOR_LOGS),
    ) as run:
        _write_parquet(df, SILVER_SENSOR_LOGS)
        run.rows_processed = len(df)

    console.print(
        f"  [silver] Sensor logs -> {len(df)} rows written to {SILVER_SENSOR_LOGS}"
    )
    return len(df)


# ── Entrypoint ────────────────────────────────────────────────────────────────
def run_silver_refinement(skip_llm: bool = False) -> dict:
    """
    Run the full Silver refinement pass.

    Args:
        skip_llm: If True, skip Claude-based service note parsing (useful for
                  offline testing).  Service notes table will be empty.
    """
    ensure_directories()
    console.rule("[bold]Silver Refinement Pipeline")

    client = None
    if not skip_llm:
        if not ANTHROPIC_API_KEY:
            console.print(
                "[red]ANTHROPIC_API_KEY not set.  "
                "Run with --skip-llm to bypass service note parsing.[/]"
            )
            raise EnvironmentError("ANTHROPIC_API_KEY is required for Silver pipeline.")
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    results = {
        "service_notes_rows": process_service_notes(client) if not skip_llm else 0,
        "quality_complaints_rows": process_quality_complaints(),
        "sensor_log_rows": process_sensor_logs(),
    }

    console.rule("[bold]Silver complete")
    return results


if __name__ == "__main__":
    import sys
    skip = "--skip-llm" in sys.argv
    run_silver_refinement(skip_llm=skip)
