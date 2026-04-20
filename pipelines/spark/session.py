"""
SparkSession factory — works in local mode and on Databricks.

The same code runs:
  - Locally via `spark-submit` or `python -m pipelines.spark.run_pipeline_spark`
    (uses local[*] master, reads/writes to local filesystem)
  - On Databricks via a Job cluster
    (uses the cluster's pre-configured SparkSession, reads/writes to DBFS/S3/ADLS)

Environment detection:
  - If DATABRICKS_RUNTIME_VERSION is set, we are on a Databricks cluster.
    SparkSession is already available globally — we just call getOrCreate().
  - Otherwise we build a local session with Delta Lake configured.
"""

import os

from pyspark.sql import SparkSession


def get_spark(app_name: str = "rca-agent") -> SparkSession:
    """
    Return a SparkSession appropriate for the current runtime environment.

    Local dev:   master=local[*], Delta Lake JAR auto-configured.
    Databricks:  Returns the pre-existing cluster session (getOrCreate() is idempotent).
    """
    on_databricks = bool(os.getenv("DATABRICKS_RUNTIME_VERSION"))

    if on_databricks:
        # On Databricks, SparkSession is already configured by the platform
        return SparkSession.builder.appName(app_name).getOrCreate()

    # Local: configure Delta Lake support
    builder = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        .config("spark.databricks.delta.retentionDurationCheck.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")   # low for local dev
        .config("spark.driver.memory", "2g")
        .config("spark.ui.enabled", "false")           # suppress Spark UI
    )

    try:
        from delta import configure_spark_with_delta_pip
        spark = configure_spark_with_delta_pip(builder).getOrCreate()
    except ImportError:
        # delta-spark not installed — fall back to plain Parquet writes
        spark = builder.getOrCreate()

    spark.sparkContext.setLogLevel("WARN")
    return spark
