"""
Spark pipeline orchestrator — runs the full Medallion stack using PySpark.

Usage:
    # Local (auto-downloads Delta Lake JARs on first run)
    python -m pipelines.spark.run_pipeline_spark

    # Databricks (submit as a job or run in a notebook)
    spark-submit --packages io.delta:delta-spark_2.12:3.2.0 \\
        pipelines/spark/run_pipeline_spark.py

    # With options
    python -m pipelines.spark.run_pipeline_spark --skip-llm --no-seed
"""

import sys

from core.logging import configure_logging, get_logger
from config.settings import settings

configure_logging(level=settings.LOG_LEVEL, json_output=settings.LOG_JSON)
log = get_logger(__name__)


def main(skip_llm: bool = False, seed: bool = True) -> None:
    from pipelines.spark.session import get_spark

    log.info("spark_pipeline.started", extra={"skip_llm": skip_llm, "seed": seed})
    spark = get_spark("rca-full-pipeline")

    if seed:
        log.info("spark_pipeline.seeding")
        from data.seeds.generate_data import main as gen_data
        gen_data()

    log.info("spark_pipeline.bronze")
    from pipelines.spark.bronze_ingestion_spark import run_bronze_spark
    run_bronze_spark(spark)

    log.info("spark_pipeline.silver")
    from pipelines.spark.silver_refinement_spark import run_silver_spark
    run_silver_spark(spark, skip_llm=skip_llm)

    log.info("spark_pipeline.gold")
    from pipelines.spark.gold_unification_spark import run_gold_spark
    run_gold_spark(spark)

    log.info("spark_pipeline.vector_store")
    from vector_store.embeddings import build_vector_store
    build_vector_store()

    spark.stop()
    log.info("spark_pipeline.complete")


if __name__ == "__main__":
    skip = "--skip-llm" in sys.argv
    no_seed = "--no-seed" in sys.argv
    main(skip_llm=skip, seed=not no_seed)
