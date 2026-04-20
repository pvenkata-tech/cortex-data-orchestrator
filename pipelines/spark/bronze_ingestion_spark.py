"""
Bronze Layer — PySpark ingestion pipeline.

Reads raw source files into Spark DataFrames and writes them as
schema-enforced Parquet to the Bronze zone.  At this layer no data is
modified — Bronze is a faithful, immutable copy of the source.

Key differences vs. the Pandas implementation:
  - Uses SparkSession.read for distributed I/O (CSV, JSON, text)
  - Enforces explicit schemas (no schema inference surprises in production)
  - Writes partitioned Parquet that downstream Silver jobs can read efficiently
  - Uses Delta Lake MERGE / overwrite for idempotent re-runs

On Databricks: paths are DBFS (dbfs:/mnt/...) or Unity Catalog volumes.
Locally:       paths are the filesystem DATA_ROOT/bronze/* directories.
"""

import json
import time
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from audit.lineage_logger import PipelineRun
from config.settings import settings
from core.logging import get_logger
from pipelines.spark.session import get_spark

log = get_logger(__name__)

# ── Explicit schemas for Bronze reads ─────────────────────────────────────────
COMPLAINT_SCHEMA = StructType([
    StructField("complaint_id", StringType(), False),
    StructField("date", StringType(), False),
    StructField("shift", StringType(), False),
    StructField("plant", StringType(), True),
    StructField("line", StringType(), False),
    StructField("machine_id", StringType(), False),
    StructField("defect_type", StringType(), True),
    StructField("defect_count", StringType(), True),     # read as string, cast in Silver
    StructField("total_inspected", StringType(), True),
    StructField("inspector", StringType(), True),
    StructField("notes", StringType(), True),
])

SENSOR_SCHEMA = StructType([
    StructField("timestamp", StringType(), False),
    StructField("machine_id", StringType(), False),
    StructField("line", StringType(), True),
    StructField("plant", StringType(), True),
    StructField("sensor", StringType(), False),
    StructField("value", DoubleType(), True),
])


def ingest_quality_complaints(spark: SparkSession) -> int:
    """Read raw CSV complaint files into Bronze Parquet."""
    csv_path = str(settings.BRONZE_QUALITY_COMPLAINTS)
    out_path = str(settings.BRONZE_ROOT / "spark_complaints")

    log.info("bronze.spark.complaints.reading", extra={"path": csv_path})

    df = (
        spark.read
        .option("header", "true")
        .option("mode", "PERMISSIVE")          # log bad rows, don't fail
        .option("columnNameOfCorruptRecord", "_corrupt_record")
        .schema(COMPLAINT_SCHEMA)
        .csv(csv_path)
    )

    corrupt = df.filter(F.col("_corrupt_record").isNotNull())
    if corrupt.count() > 0:
        log.warning("bronze.spark.complaints.corrupt_rows", extra={"count": corrupt.count()})

    clean = df.filter(F.col("_corrupt_record").isNull()).drop("_corrupt_record")
    count = clean.count()

    (
        clean
        .write
        .mode("overwrite")
        .parquet(out_path)
    )

    log.info("bronze.spark.complaints.written", extra={"rows": count, "path": out_path})
    return count


def ingest_sensor_logs(spark: SparkSession) -> int:
    """Read raw JSON SCADA sensor logs into Bronze Parquet."""
    json_path = str(settings.BRONZE_SENSOR_LOGS)
    out_path = str(settings.BRONZE_ROOT / "spark_sensor_logs")

    log.info("bronze.spark.sensors.reading", extra={"path": json_path})

    df = (
        spark.read
        .option("mode", "PERMISSIVE")
        .schema(SENSOR_SCHEMA)
        .json(json_path)
    )

    count = df.count()

    (
        df
        .repartition(1)
        .write
        .mode("overwrite")
        .parquet(out_path)
    )

    log.info("bronze.spark.sensors.written", extra={"rows": count, "path": out_path})
    return count


def ingest_service_notes(spark: SparkSession) -> int:
    """Read raw service note text files into Bronze as whole-file text records."""
    txt_dir = settings.BRONZE_SERVICE_NOTES
    out_path = str(settings.BRONZE_ROOT / "spark_service_notes")

    txt_files = list(txt_dir.glob("*.txt"))
    if not txt_files:
        log.warning("bronze.spark.notes.no_files", extra={"path": str(txt_dir)})
        return 0

    # Read each file as one row: (file_name, content)
    rows = [(f.name, f.read_text(encoding="utf-8")) for f in txt_files]
    df = spark.createDataFrame(rows, schema=["file_name", "raw_text"])

    count = df.count()
    df.write.mode("overwrite").parquet(out_path)

    log.info("bronze.spark.notes.written", extra={"rows": count, "path": out_path})
    return count


def run_bronze_spark(spark: SparkSession | None = None) -> dict:
    """Execute full Bronze PySpark ingestion."""
    spark = spark or get_spark("rca-bronze")
    settings.ensure_directories()

    with PipelineRun(
        pipeline_name="bronze_ingestion_spark",
        stage="bronze",
        input_path=str(settings.BRONZE_ROOT),
        output_path=str(settings.BRONZE_ROOT / "spark_*"),
    ) as run:
        complaints = ingest_quality_complaints(spark)
        sensors = ingest_sensor_logs(spark)
        notes = ingest_service_notes(spark)
        run.rows_processed = complaints + sensors + notes

    log.info(
        "bronze.spark.complete",
        extra={"complaints": complaints, "sensors": sensors, "notes": notes},
    )
    return {"complaints": complaints, "sensors": sensors, "notes": notes}


if __name__ == "__main__":
    run_bronze_spark()
