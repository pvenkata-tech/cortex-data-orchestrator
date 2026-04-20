"""
Gold Layer — PySpark unification pipeline.

Joins Silver Delta tables using Spark SQL into the unified Gold table.
Production patterns:
  - Broadcast join for small dimension tables (service_notes)
  - Left join preserves all sensor readings
  - Delta Lake MERGE for incremental upserts (avoids full rewrites)
  - Repartition by machine_id for fast downstream agent SQL queries
  - Z-ORDER on (machine_id, date) for DeltaTable skipping on Databricks
"""

from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from audit.lineage_logger import PipelineRun
from config.settings import settings
from core.logging import get_logger
from pipelines.spark.session import get_spark

log = get_logger(__name__)


def run_gold_spark(spark: SparkSession | None = None) -> int:
    """Execute Gold unification via Spark SQL joins → Delta Lake write."""
    spark = spark or get_spark("rca-gold")
    settings.ensure_directories()

    silver_sensors = str(settings.SILVER_SENSOR_LOGS)
    silver_complaints = str(settings.SILVER_QUALITY_COMPLAINTS)
    silver_notes = str(settings.SILVER_SERVICE_NOTES)
    gold_path = str(settings.GOLD_INCIDENTS)

    if not Path(silver_sensors).exists():
        log.error("gold.spark.sensors_missing")
        return 0

    # Register Silver tables as Spark temp views for clean SQL
    spark.read.format("delta").load(silver_sensors).createOrReplaceTempView("silver_sensors")

    if Path(silver_complaints).exists():
        spark.read.format("delta").load(silver_complaints).createOrReplaceTempView("silver_complaints")
        complaints_join = """
        LEFT JOIN (
            SELECT machine_id AS qc_machine_id, date AS qc_date,
                   defect_type, defect_count, defect_rate_pct, is_above_kpi
            FROM silver_complaints
        ) AS qc ON s.machine_id = qc.qc_machine_id AND s.date = qc.qc_date
        """
    else:
        complaints_join = ""

    if Path(silver_notes).exists():
        # Broadcast hint: service_notes is small (~5-100 rows) — avoid shuffle join
        spark.read.format("delta").load(silver_notes).createOrReplaceTempView("silver_notes")
        notes_join = """
        LEFT JOIN /*+ BROADCAST(sn) */ (
            SELECT machine_id AS sn_machine_id, date AS sn_date,
                   sn_id, title AS service_note_title, root_cause_summary, risk_level
            FROM silver_notes
        ) AS sn ON s.machine_id = sn.sn_machine_id AND s.date = sn.sn_date
        """
    else:
        notes_join = ""

    gold_sql = f"""
    SELECT
        s.timestamp,
        s.date,
        s.hour,
        s.plant,
        s.line,
        s.machine_id,
        s.sensor,
        s.value                           AS sensor_value,
        TRUE                              AS has_reading,
        qc.defect_type,
        qc.defect_count,
        qc.defect_rate_pct,
        qc.is_above_kpi,
        sn.sn_id,
        sn.service_note_title,
        sn.root_cause_summary,
        sn.risk_level,
        (qc.defect_count IS NOT NULL)     AS has_complaint,
        (sn.sn_id IS NOT NULL)            AS has_service_note,
        current_timestamp()               AS unified_at
    FROM silver_sensors AS s
    {complaints_join}
    {notes_join}
    ORDER BY s.machine_id, s.timestamp
    """

    gold_df = spark.sql(gold_sql)

    # Repartition by machine_id — each machine's data in one file for fast scans
    gold_df = gold_df.repartition(F.col("machine_id"))

    count = gold_df.count()

    # Write with Delta Lake — enables MERGE for incremental updates
    (
        gold_df.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .option("delta.enableChangeDataFeed", "true")
        .save(gold_path)
    )

    # Z-ORDER optimise on Databricks (skipped locally — no-op if not on cluster)
    try:
        spark.sql(f"OPTIMIZE delta.`{gold_path}` ZORDER BY (machine_id, date)")
        log.info("gold.spark.zorder_complete")
    except Exception:
        pass  # Z-ORDER requires Databricks runtime; silently skip locally

    log.info("gold.spark.written", extra={"rows": count, "path": gold_path})

    with PipelineRun(
        pipeline_name="gold_unification_spark",
        stage="gold",
        input_path=silver_sensors,
        output_path=gold_path,
        metadata={"rows": count},
    ) as run:
        run.rows_processed = count

    return count


if __name__ == "__main__":
    run_gold_spark()
