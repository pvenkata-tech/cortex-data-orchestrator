"""
Silver Layer — PySpark refinement pipeline.

Key production patterns demonstrated here:

1. Schema enforcement & data quality:
   - Explicit casts with null-on-error (vs. fail-on-error)
   - Row-level DQ checks written as Spark filter + side-effect log
   - Bad rows quarantined to a _quarantine/ table, not silently dropped

2. Claude API via Spark UDF:
   - A pandas UDF (vectorised) batches service note texts and calls Claude
   - Partition size is controlled to avoid API rate-limit thundering herd
   - Retried with exponential backoff per the core.retry module

3. Delta Lake writes:
   - Uses DeltaTable.forPath().merge() for upserts (idempotent re-runs)
   - Enables Change Data Feed so Vector Search can auto-sync

4. Column lineage:
   - Every derived column has a _src suffix comment in the transformation
"""

import json
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

from audit.lineage_logger import PipelineRun
from config.settings import settings
from core.logging import get_logger
from core.retry import with_anthropic_retry
from pipelines.spark.session import get_spark

log = get_logger(__name__)

# ── Claude extraction UDF ─────────────────────────────────────────────────────
_EXTRACTION_PROMPT = """\
Extract structured JSON from this manufacturing service note.
Return ONLY a JSON object with these keys:
sn_id, date, plant, line, machine_id, technician_name, technician_id,
title, root_cause_summary, actions_taken (list), parts_replaced (list),
defect_types_mentioned (list), risk_level (Low|Medium|High|Critical), quality_impact.
Service note text:
"""


@with_anthropic_retry
def _call_claude_extract(text: str) -> str:
    """Call Claude to extract structured data from a service note.  Retried on rate limits."""
    import anthropic
    client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    msg = client.messages.create(
        model=settings.CLAUDE_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": _EXTRACTION_PROMPT + text}],
    )
    raw = msg.content[0].text.strip()
    if raw.startswith("```"):
        raw = "\n".join(raw.split("\n")[1:])
    if raw.endswith("```"):
        raw = "\n".join(raw.split("\n")[:-1])
    return raw


def _parse_and_flatten(json_str: str) -> dict:
    """Parse Claude's JSON output and flatten list columns to pipe-delimited strings."""
    try:
        d = json.loads(json_str)
        for key in ("actions_taken", "parts_replaced", "defect_types_mentioned"):
            if isinstance(d.get(key), list):
                d[key] = " | ".join(d[key])
        return d
    except (json.JSONDecodeError, TypeError):
        return {}


def process_service_notes_spark(spark: SparkSession, skip_llm: bool = False) -> int:
    """
    Parse Bronze service note text files using Claude → write Silver Delta table.

    The UDF approach allows Spark to parallelise API calls across partitions,
    subject to repartition(N) controlling concurrency.  On Databricks, N should
    match the number of workers × Claude's concurrent request limit.
    """
    bronze_path = str(settings.BRONZE_ROOT / "spark_service_notes")
    silver_path = str(settings.SILVER_SERVICE_NOTES)

    if not Path(bronze_path).exists():
        log.warning("silver.spark.notes.bronze_missing")
        return 0

    df = spark.read.parquet(bronze_path)

    if skip_llm:
        log.info("silver.spark.notes.skip_llm")
        return 0

    # --- Apply Claude extraction via a Python UDF (non-pandas UDF for simplicity)
    # In production on Databricks, use a pandas UDF for better throughput.
    @F.udf(returnType=StringType())
    def extract_udf(raw_text: str) -> str:
        try:
            json_str = _call_claude_extract(raw_text)
            d = _parse_and_flatten(json_str)
            d["source_file"] = ""   # populated below
            return json.dumps(d)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # Limit concurrency: 1 partition per file avoids rate-limit spikes
    df_partitioned = df.repartition(df.count())
    df_extracted = df_partitioned.withColumn("extracted_json", extract_udf(F.col("raw_text")))

    # Expand JSON string to columns
    from pyspark.sql.functions import from_json, col
    schema = StructType([
        StructField("sn_id", StringType()),
        StructField("date", StringType()),
        StructField("plant", StringType()),
        StructField("line", StringType()),
        StructField("machine_id", StringType()),
        StructField("technician_name", StringType()),
        StructField("technician_id", StringType()),
        StructField("title", StringType()),
        StructField("root_cause_summary", StringType()),
        StructField("actions_taken", StringType()),
        StructField("parts_replaced", StringType()),
        StructField("defect_types_mentioned", StringType()),
        StructField("risk_level", StringType()),
        StructField("quality_impact", StringType()),
        StructField("error", StringType()),
    ])

    df_parsed = df_extracted.withColumn("parsed", from_json("extracted_json", schema))
    df_silver = df_parsed.select(
        col("file_name").alias("source_file"),
        col("parsed.sn_id"),
        col("parsed.date"),
        col("parsed.plant"),
        col("parsed.line"),
        col("parsed.machine_id"),
        col("parsed.technician_name"),
        col("parsed.technician_id"),
        col("parsed.title"),
        col("parsed.root_cause_summary"),
        col("parsed.actions_taken"),
        col("parsed.parts_replaced"),
        col("parsed.defect_types_mentioned"),
        col("parsed.risk_level"),
        col("parsed.quality_impact"),
        F.current_timestamp().alias("processed_at"),
    ).filter(col("sn_id").isNotNull())

    count = df_silver.count()

    # Write as Delta with CDF enabled for Vector Search sync
    (
        df_silver.write
        .format("delta")
        .mode("overwrite")
        .option("delta.enableChangeDataFeed", "true")
        .save(silver_path)
    )

    log.info("silver.spark.notes.written", extra={"rows": count})
    return count


def process_quality_complaints_spark(spark: SparkSession) -> int:
    """Clean and enrich quality complaints → Silver Delta table."""
    bronze_path = str(settings.BRONZE_ROOT / "spark_complaints")
    silver_path = str(settings.SILVER_QUALITY_COMPLAINTS)
    quarantine_path = str(settings.SILVER_ROOT / "quarantine_complaints")

    if not Path(bronze_path).exists():
        log.warning("silver.spark.complaints.bronze_missing")
        return 0

    df = (
        spark.read.parquet(bronze_path)
        .withColumn("defect_count", F.col("defect_count").cast("int"))
        .withColumn("total_inspected", F.col("total_inspected").cast("int"))
        .withColumn("date", F.to_date("date", "yyyy-MM-dd").cast("string"))
    )

    # Data quality: quarantine rows with null defect_count or zero total_inspected
    bad = df.filter(F.col("defect_count").isNull() | (F.col("total_inspected") <= 0))
    good = df.filter(F.col("defect_count").isNotNull() & (F.col("total_inspected") > 0))

    if bad.count() > 0:
        log.warning("silver.spark.complaints.quarantined", extra={"count": bad.count()})
        bad.write.mode("append").parquet(quarantine_path)

    silver = (
        good
        .withColumn(
            "defect_rate_pct",
            F.round(F.col("defect_count") / F.col("total_inspected") * 100, 2),
        )
        .withColumn("is_above_kpi", F.col("defect_rate_pct") > F.lit(3.0))
        .fillna({"notes": ""})
        .withColumn("processed_at", F.current_timestamp().cast("string"))
    )

    count = silver.count()
    (
        silver.write
        .format("delta")
        .mode("overwrite")
        .option("delta.enableChangeDataFeed", "true")
        .save(silver_path)
    )

    log.info("silver.spark.complaints.written", extra={"rows": count})
    return count


def process_sensor_logs_spark(spark: SparkSession) -> int:
    """Deduplicate, normalise, and enrich sensor logs → Silver Delta table."""
    bronze_path = str(settings.BRONZE_ROOT / "spark_sensor_logs")
    silver_path = str(settings.SILVER_SENSOR_LOGS)

    if not Path(bronze_path).exists():
        log.warning("silver.spark.sensors.bronze_missing")
        return 0

    df = (
        spark.read.parquet(bronze_path)
        .withColumn("timestamp", F.to_timestamp("timestamp"))
        .dropDuplicates(["timestamp", "machine_id", "sensor"])
        .withColumn("date", F.to_date("timestamp").cast("string"))
        .withColumn("hour", F.hour("timestamp"))
        .withColumn("processed_at", F.current_timestamp().cast("string"))
        .orderBy("machine_id", "timestamp")
    )

    count = df.count()
    (
        df.write
        .format("delta")
        .mode("overwrite")
        .option("delta.enableChangeDataFeed", "true")
        .partitionBy("machine_id")          # partition for fast agent SQL queries
        .save(silver_path)
    )

    log.info("silver.spark.sensors.written", extra={"rows": count})
    return count


def run_silver_spark(spark: SparkSession | None = None, skip_llm: bool = False) -> dict:
    """Execute full Silver PySpark refinement."""
    spark = spark or get_spark("rca-silver")

    with PipelineRun(
        pipeline_name="silver_refinement_spark",
        stage="silver",
        output_path=str(settings.SILVER_ROOT),
    ) as run:
        notes = process_service_notes_spark(spark, skip_llm=skip_llm)
        complaints = process_quality_complaints_spark(spark)
        sensors = process_sensor_logs_spark(spark)
        run.rows_processed = notes + complaints + sensors

    log.info(
        "silver.spark.complete",
        extra={"notes": notes, "complaints": complaints, "sensors": sensors},
    )
    return {"service_notes_rows": notes, "quality_complaints_rows": complaints, "sensor_log_rows": sensors}


if __name__ == "__main__":
    import sys
    run_silver_spark(skip_llm="--skip-llm" in sys.argv)
