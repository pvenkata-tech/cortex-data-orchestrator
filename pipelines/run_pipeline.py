"""
Orchestrator — runs the full Medallion pipeline in sequence:
  1. (Optional) Generate synthetic seed data
  2. Bronze ingestion
  3. Silver refinement  (Claude parses service notes)
  4. Gold unification   (DuckDB joins all Silver tables)
  5. Build vector store (ChromaDB indexes service notes)
"""

import sys
from rich.console import Console

console = Console()


def main(skip_llm: bool = False, seed: bool = True) -> None:
    console.rule("[bold blue]Autonomous Quality & Reliability Agent — Pipeline Run")

    if seed:
        console.print("\n[bold]Step 0:[/] Generating synthetic seed data...")
        from data.seeds.generate_data import main as gen_data
        gen_data()

    console.print("\n[bold]Step 1:[/] Bronze ingestion...")
    from pipelines.bronze_ingestion import run_bronze_ingestion
    run_bronze_ingestion()

    console.print("\n[bold]Step 2:[/] Silver refinement...")
    from pipelines.silver_refinement import run_silver_refinement
    run_silver_refinement(skip_llm=skip_llm)

    console.print("\n[bold]Step 3:[/] Gold unification...")
    from pipelines.gold_unification import run_gold_unification
    run_gold_unification()

    console.print("\n[bold]Step 4:[/] Building vector store from service notes...")
    from vector_store.embeddings import build_vector_store
    build_vector_store()

    console.rule("[bold green]Pipeline complete — system ready for agent queries")


if __name__ == "__main__":
    skip = "--skip-llm" in sys.argv
    no_seed = "--no-seed" in sys.argv
    main(skip_llm=skip, seed=not no_seed)
