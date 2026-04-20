"""
Bronze Layer — Raw Ingestion Pipeline.

Reads raw source files and registers them in the audit log without modifying
content.  The bronze layer is immutable: files land exactly as received from
source systems (OCR'd PDF text, ERP-exported CSV, SCADA JSON).

Key responsibilities:
  - Validate that expected files exist and are non-empty.
  - Compute file-level metadata (size, row counts, hash).
  - Write a Bronze manifest (JSON) that downstream Silver pipelines consume.
  - Record every ingestion event in the lineage DB.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from audit.lineage_logger import PipelineRun
from config.settings import (
    BRONZE_QUALITY_COMPLAINTS,
    BRONZE_SENSOR_LOGS,
    BRONZE_SERVICE_NOTES,
    DATA_ROOT,
    ensure_directories,
)

console = Console()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:16]  # truncated for readability in manifest


def _ingest_service_notes() -> list[dict]:
    """Register raw service note text files."""
    records = []
    for txt_file in sorted(BRONZE_SERVICE_NOTES.glob("*.txt")):
        content = txt_file.read_text(encoding="utf-8")
        records.append(
            {
                "source_file": str(txt_file),
                "file_name": txt_file.name,
                "data_type": "service_note",
                "format": "text/plain",
                "size_bytes": txt_file.stat().st_size,
                "sha256_prefix": _sha256(txt_file),
                "line_count": content.count("\n"),
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    return records


def _ingest_quality_complaints() -> list[dict]:
    """Register raw CSV quality complaint exports."""
    records = []
    for csv_file in sorted(BRONZE_QUALITY_COMPLAINTS.glob("*.csv")):
        df = pd.read_csv(csv_file)
        records.append(
            {
                "source_file": str(csv_file),
                "file_name": csv_file.name,
                "data_type": "quality_complaint",
                "format": "text/csv",
                "size_bytes": csv_file.stat().st_size,
                "sha256_prefix": _sha256(csv_file),
                "row_count": len(df),
                "column_count": len(df.columns),
                "columns": list(df.columns),
                "date_range": {
                    "min": str(df["date"].min()),
                    "max": str(df["date"].max()),
                },
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    return records


def _ingest_sensor_logs() -> list[dict]:
    """Register raw JSON SCADA sensor log dumps."""
    records = []
    for json_file in sorted(BRONZE_SENSOR_LOGS.glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        records.append(
            {
                "source_file": str(json_file),
                "file_name": json_file.name,
                "data_type": "sensor_log",
                "format": "application/json",
                "size_bytes": json_file.stat().st_size,
                "sha256_prefix": _sha256(json_file),
                "record_count": len(data),
                "machines": sorted({r["machine_id"] for r in data}),
                "sensors": sorted({r["sensor"] for r in data}),
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    return records


def run_bronze_ingestion() -> dict:
    """
    Execute the full bronze ingestion pass.
    Returns a manifest dict describing all ingested assets.
    """
    ensure_directories()

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "service_notes": [],
        "quality_complaints": [],
        "sensor_logs": [],
    }

    with PipelineRun(
        pipeline_name="bronze_ingestion",
        stage="bronze",
        input_path=str(DATA_ROOT / "bronze"),
        output_path=str(DATA_ROOT / "bronze" / "manifest.json"),
    ) as run:
        manifest["service_notes"] = _ingest_service_notes()
        manifest["quality_complaints"] = _ingest_quality_complaints()
        manifest["sensor_logs"] = _ingest_sensor_logs()

        total_rows = (
            sum(r.get("line_count", 0) for r in manifest["service_notes"])
            + sum(r.get("row_count", 0) for r in manifest["quality_complaints"])
            + sum(r.get("record_count", 0) for r in manifest["sensor_logs"])
        )
        run.rows_processed = total_rows

    # Persist manifest for Silver pipeline
    manifest_path = DATA_ROOT / "bronze" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    _print_summary(manifest)
    return manifest


def _print_summary(manifest: dict) -> None:
    table = Table(title="Bronze Ingestion Summary", show_header=True)
    table.add_column("Type", style="bold")
    table.add_column("Files")
    table.add_column("Records")

    sn = manifest["service_notes"]
    qc = manifest["quality_complaints"]
    sl = manifest["sensor_logs"]

    table.add_row("Service Notes (PDF/text)", str(len(sn)), str(sum(r["line_count"] for r in sn)))
    table.add_row(
        "Quality Complaints (CSV)",
        str(len(qc)),
        str(sum(r["row_count"] for r in qc)),
    )
    table.add_row(
        "Sensor Logs (JSON)",
        str(len(sl)),
        str(sum(r["record_count"] for r in sl)),
    )
    console.print(table)


if __name__ == "__main__":
    run_bronze_ingestion()
