"""
Autonomous Quality & Reliability Agent — CLI Entry Point.

Commands:
  pipeline    Run the full Medallion ETL pipeline (Bronze -> Silver -> Gold -> Vector Store).
  ask         Ask the agent a natural language question about manufacturing quality.
  audit       View the agent's audit trail (lineage DB).
  demo        Run a pre-built demo scenario showing end-to-end agent reasoning.

Usage:
  python main.py pipeline [--skip-llm] [--no-seed]
  python main.py ask "Why did Line-A see a spike in defects in early April?"
  python main.py audit [--sessions N]
  python main.py demo
"""

import sys
import textwrap
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

console = Console()


# ── pipeline ──────────────────────────────────────────────────────────────────
def cmd_pipeline(args: list[str]) -> None:
    skip_llm = "--skip-llm" in args
    no_seed = "--no-seed" in args
    from pipelines.run_pipeline import main as run_pipe
    run_pipe(skip_llm=skip_llm, seed=not no_seed)


# ── ask ───────────────────────────────────────────────────────────────────────
def cmd_ask(question: str) -> None:
    from agent.graph import run_agent

    console.rule(f"[bold blue]Agent Query")
    console.print(Panel(question, title="Question", border_style="blue"))
    console.print("\n[dim]Agent is reasoning... (this may take 15-30 seconds)[/]\n")

    answer = run_agent(question)

    console.print(Panel(Markdown(answer), title="Agent Response", border_style="green"))


# ── audit ─────────────────────────────────────────────────────────────────────
def cmd_audit(args: list[str]) -> None:
    from audit.lineage_logger import get_pipeline_history, get_rca_reports

    console.rule("[bold]Audit Trail — Pipeline History")
    history = get_pipeline_history(limit=20)
    if not history:
        console.print("[yellow]No pipeline runs recorded yet.[/]")
    else:
        t = Table(show_header=True)
        for col in ["pipeline_name", "stage", "started_at", "status", "rows_processed"]:
            t.add_column(col)
        for row in history:
            t.add_row(
                row["pipeline_name"],
                row["stage"],
                (row["started_at"] or "")[:19],
                row["status"],
                str(row.get("rows_processed") or ""),
            )
        console.print(t)

    console.rule("[bold]Audit Trail — RCA Reports")
    reports = get_rca_reports(limit=10)
    if not reports:
        console.print("[yellow]No RCA reports recorded yet.[/]")
    else:
        for r in reports:
            console.print(
                Panel(
                    textwrap.shorten(r.get("conclusion") or r.get("query", ""), 200),
                    title=f"Report {r['report_id'][:8]}... | {r['created_at'][:19]}",
                )
            )


# ── demo ──────────────────────────────────────────────────────────────────────
DEMO_QUESTIONS = [
    (
        "Defect spike investigation",
        "Why did Assembly Line A in Plant 4 see a spike in surface finish defects "
        "during the first week of April 2026? Please identify the root cause.",
    ),
    (
        "Sensor anomaly check",
        "Were there any sensor anomalies on machine MDU-A01 during March 31 to "
        "April 5, 2026? If so, what do they indicate?",
    ),
    (
        "Coolant system failure",
        "What caused the emergency shutdown on Line-B in April 2026 and what "
        "systemic changes were recommended?",
    ),
]


def cmd_demo(args: list[str]) -> None:
    from agent.graph import run_agent

    console.rule("[bold magenta]Demo: Autonomous RCA Agent")
    console.print(
        "[dim]Running pre-built demo queries against the manufacturing dataset...[/]\n"
    )

    idx_arg = next((a for a in args if a.isdigit()), None)
    questions = [DEMO_QUESTIONS[int(idx_arg) - 1]] if idx_arg else DEMO_QUESTIONS[:1]

    for title, question in questions:
        console.rule(f"[bold]{title}")
        console.print(Panel(question, title="Question", border_style="blue"))
        console.print("[dim]Reasoning...[/]\n")

        answer = run_agent(question)
        console.print(Panel(Markdown(answer), title="Agent Response", border_style="green"))
        console.print()


# ── dispatch ──────────────────────────────────────────────────────────────────
def main() -> None:
    args = sys.argv[1:]

    if not args:
        console.print(
            textwrap.dedent("""\
            [bold]Autonomous Quality & Reliability Agent[/]

            Commands:
              [cyan]pipeline[/]  [--skip-llm] [--no-seed]   Run Medallion ETL pipeline
              [cyan]ask[/]       "<question>"                Ask the agent a question
              [cyan]audit[/]                                  View audit trail
              [cyan]demo[/]      [1|2|3]                     Run demo scenario
            """)
        )
        return

    cmd = args[0].lower()
    rest = args[1:]

    if cmd == "pipeline":
        cmd_pipeline(rest)
    elif cmd == "ask":
        if not rest:
            console.print("[red]Usage: python main.py ask \"<your question>\"[/]")
            sys.exit(1)
        cmd_ask(" ".join(rest))
    elif cmd == "audit":
        cmd_audit(rest)
    elif cmd == "demo":
        cmd_demo(rest)
    else:
        console.print(f"[red]Unknown command: {cmd}[/]")
        sys.exit(1)


if __name__ == "__main__":
    main()
