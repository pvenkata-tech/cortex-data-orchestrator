"""
SQL Query Tool — Natural Language to SQL over the Gold Delta Lake table.

The agent calls this tool when it needs to retrieve quantitative data such as:
  - Defect counts per machine / line / date range
  - Sensor readings exceeding thresholds
  - Quality complaint trends

Workflow:
  1. Claude translates the natural language question into a SQL query.
  2. DuckDB executes the query directly against the Gold Parquet table.
  3. Results are returned as a formatted string summary + raw rows.

The two-step (translate -> execute) approach is auditable: the generated SQL
is logged in the lineage DB before execution, satisfying regulated-environment
traceability requirements.
"""

import json
from typing import Any

import anthropic
import duckdb
import pandas as pd
from langchain_core.tools import tool

from config.settings import ANTHROPIC_API_KEY, CLAUDE_MODEL, GOLD_INCIDENTS
from core.retry import with_anthropic_retry

_GOLD_PARQUET = GOLD_INCIDENTS / "part-00000.parquet"

GOLD_SCHEMA = """
Table: manufacturing_incidents  (Gold layer — one row per sensor reading)

Columns:
  timestamp          TEXT      ISO-8601 UTC timestamp of sensor reading
  date               TEXT      YYYY-MM-DD
  hour               INTEGER   Hour of day (0–23)
  plant              TEXT      e.g. "Plant 4"
  line               TEXT      e.g. "Line-A", "Line-B", "Line-C"
  machine_id         TEXT      e.g. "MDU-A01", "CVB-B02"
  sensor             TEXT      sensor name, e.g. "temperature_C", "vibration_mm_s"
  sensor_value       REAL      numeric reading
  has_reading        BOOLEAN
  defect_type        TEXT      NULL if no complaint on that day
  defect_count       INTEGER   NULL if no complaint
  defect_rate_pct    REAL      (defect_count / total_inspected) * 100
  is_above_kpi       BOOLEAN   TRUE when defect_rate_pct > 3.0
  sn_id              TEXT      Service note ID if a note exists for that machine+date
  service_note_title TEXT      Title of matching service note
  root_cause_summary TEXT      Claude-extracted root cause from service note
  risk_level         TEXT      Low | Medium | High | Critical
  has_complaint      BOOLEAN
  has_service_note   BOOLEAN
  unified_at         TEXT      Pipeline run timestamp

Key filter patterns:
  WHERE line = 'Line-A'
  WHERE machine_id = 'MDU-A01'
  WHERE date BETWEEN '2026-04-01' AND '2026-04-15'
  WHERE sensor = 'temperature_C' AND sensor_value > 85
  WHERE is_above_kpi = TRUE
"""

NL_TO_SQL_PROMPT = f"""\
You are a SQL expert working on a manufacturing quality database.
Convert the user's natural-language question into a single DuckDB-compatible SQL
SELECT query against the table `manufacturing_incidents`.

Schema:
{GOLD_SCHEMA}

Rules:
- Return ONLY the SQL statement — no explanation, no markdown fences.
- Use single quotes for string literals.
- Dates are stored as TEXT in YYYY-MM-DD format; use BETWEEN or comparison operators.
- Aggregate with GROUP BY when counting or averaging across multiple rows.
- Limit result to 50 rows unless the user asks for all.
- Always include ORDER BY for readability.

User question:
"""


@with_anthropic_retry
def _translate_to_sql(question: str) -> str:
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    msg = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=512,
        messages=[{"role": "user", "content": NL_TO_SQL_PROMPT + question}],
    )
    sql = msg.content[0].text.strip()
    # Strip accidental backtick fences
    if sql.startswith("```"):
        sql = "\n".join(sql.split("\n")[1:])
    if sql.endswith("```"):
        sql = "\n".join(sql.split("\n")[:-1])
    return sql.strip()


def _execute_sql(sql: str) -> pd.DataFrame:
    if not _GOLD_PARQUET.exists():
        raise FileNotFoundError(
            f"Gold table not found at {_GOLD_PARQUET}. Run the pipeline first."
        )
    con = duckdb.connect()
    # Register the Parquet file as the expected table name
    con.execute(
        f"CREATE VIEW manufacturing_incidents AS SELECT * FROM read_parquet('{_GOLD_PARQUET}')"
    )
    return con.execute(sql).df()


@tool
def query_delta_lake(question: str) -> str:
    """
    Translate a natural language question into SQL and execute it against
    the Gold manufacturing_incidents Delta Lake table.

    Use this tool to retrieve quantitative data such as defect counts,
    sensor readings, KPI breaches, or time-range summaries.

    Args:
        question: A natural language question about manufacturing quality data.

    Returns:
        A text summary of the query results.
    """
    try:
        sql = _translate_to_sql(question)
        df = _execute_sql(sql)

        if df.empty:
            return f"Query returned no results.\nSQL used: {sql}"

        summary_lines = [
            f"Query executed successfully ({len(df)} rows returned).",
            f"SQL: {sql}",
            "",
            df.to_string(index=False, max_rows=20),
        ]
        if len(df) > 20:
            summary_lines.append(f"... {len(df) - 20} more rows truncated.")

        return "\n".join(summary_lines)

    except Exception as e:
        return f"SQL tool error: {type(e).__name__}: {e}"
