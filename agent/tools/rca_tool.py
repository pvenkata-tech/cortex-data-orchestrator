"""
Root Cause Analysis Tool — 5-Whys via Chain-of-Thought prompting.

This tool is called after the agent has gathered evidence from the SQL and
vector search tools.  It synthesises that evidence into a formal RCA report
using a structured "5-Whys" methodology, which is the industry standard in
regulated manufacturing environments (IATF 16949, ISO 13485).

The prompt uses Chain-of-Thought (CoT) prompting to:
  1. Force the model to explicitly state each "Why" before the next.
  2. Ground every assertion in the supplied evidence (reducing hallucination).
  3. Produce actionable corrective and preventive actions (CAPA).

The final output is logged to the lineage DB via the audit module.
"""

import anthropic
from langchain_core.tools import tool

from config.settings import ANTHROPIC_API_KEY, CLAUDE_MODEL
from core.retry import with_anthropic_retry

RCA_SYSTEM_PROMPT = """\
You are a senior manufacturing quality engineer specialising in Root Cause Analysis
(RCA) for regulated production environments (IATF 16949 / AS9100 / ISO 13485).

You will receive:
  - A problem statement describing a quality or reliability failure.
  - Evidence gathered from sensor data, quality complaint records, and maintenance
    service notes.

Your task is to produce a formal RCA report using the 5-Whys methodology.

Output format (EXACTLY this structure):

## Problem Statement
[Restate the problem clearly and quantitatively]

## Evidence Summary
[Bullet-point the key facts from the data provided]

## 5-Whys Analysis
**Why 1:** [Observable symptom -> immediate cause]
**Why 2:** [Immediate cause -> contributing factor]
**Why 3:** [Contributing factor -> systemic issue]
**Why 4:** [Systemic issue -> process/management gap]
**Why 5:** [Root cause — the fundamental reason this failure was possible]

## Root Cause
[One clear sentence stating the verified root cause]

## Corrective Actions (Immediate)
[Numbered list of actions to stop the current failure]

## Preventive Actions (CAPA)
[Numbered list of systemic changes to prevent recurrence]

## Confidence Assessment
**Confidence:** [High / Medium / Low]
**Rationale:** [Brief justification based on evidence quality and completeness]

Reasoning guidance:
- Each "Why" must follow logically from the previous.
- Every assertion must be traceable to the supplied evidence.
- If evidence is insufficient to answer a "Why" with confidence, state what
  additional data would be needed.
- Do NOT speculate beyond the provided evidence.
"""


@tool
def perform_rca_analysis(problem_statement: str, evidence: str) -> str:
    """
    Perform a formal 5-Whys Root Cause Analysis using Chain-of-Thought reasoning.

    Call this tool AFTER gathering evidence from the SQL tool and vector search tool.
    Provide the accumulated sensor data, defect statistics, and maintenance notes
    as the `evidence` argument.

    Args:
        problem_statement: A clear description of the quality or reliability problem,
                           e.g. "Assembly Line A in Plant 4 experienced a 10% spike
                           in surface finish defects during 2026-04-01 to 2026-04-05."
        evidence:          All relevant data gathered so far (sensor readings,
                           defect counts, maintenance notes) as a text block.

    Returns:
        A structured 5-Whys RCA report in markdown format.
    """
    try:
        return _call_rca(problem_statement, evidence)
    except Exception as e:
        return f"RCA tool error: {type(e).__name__}: {e}"


@with_anthropic_retry
def _call_rca(problem_statement: str, evidence: str) -> str:
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    user_message = (
        f"Problem Statement:\n{problem_statement}\n\n"
        f"Evidence:\n{evidence}\n\n"
        "Please perform the 5-Whys RCA analysis."
    )
    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=2048,
        system=RCA_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    return message.content[0].text
