"""
RCA analysis endpoints.

POST /api/v1/rca/analyze     — Run an agent RCA query
GET  /api/v1/rca/sessions    — List recent agent sessions
GET  /api/v1/rca/sessions/{session_id} — Full audit trail for one session
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from agent.graph import run_agent
from api.dependencies import get_audit_logger, get_request_id
from audit.lineage_logger import AgentAuditLogger, get_agent_session, get_rca_reports
from core.logging import get_logger, set_request_context
from core.schemas import AnalyzeRequest, AnalyzeResponse

log = get_logger(__name__)
router = APIRouter(prefix="/rca", tags=["RCA Analysis"])


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    status_code=status.HTTP_200_OK,
    summary="Run an autonomous Root Cause Analysis",
    description=(
        "Submits a natural language question to the LangGraph agent. "
        "The agent autonomously calls SQL, anomaly detection, vector search, "
        "and 5-Whys RCA tools to produce a structured response. "
        "Every step is logged to the audit trail."
    ),
)
async def analyze(
    body: AnalyzeRequest,
    request_id: Annotated[str, Depends(get_request_id)],
) -> AnalyzeResponse:
    session_id = body.session_id or str(uuid.uuid4())
    set_request_context(request_id=request_id, session_id=session_id)

    log.info(
        "rca.analyze.started",
        extra={"question_preview": body.question[:80], "session_id": session_id},
    )

    try:
        answer = run_agent(body.question, session_id=session_id)

        # Count steps from audit DB
        steps = get_agent_session(session_id)
        log.info(
            "rca.analyze.completed",
            extra={"session_id": session_id, "steps": len(steps)},
        )

        return AnalyzeResponse(
            session_id=session_id,
            question=body.question,
            answer=answer,
            step_count=len(steps),
            status="success",
        )

    except Exception as exc:
        log.error("rca.analyze.failed", exc_info=True, extra={"session_id": session_id})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agent execution failed: {type(exc).__name__}: {exc}",
        ) from exc


@router.get(
    "/sessions",
    summary="List recent RCA sessions",
)
async def list_sessions(limit: int = 10) -> list[dict]:
    return get_rca_reports(limit=limit)


@router.get(
    "/sessions/{session_id}",
    summary="Full audit trail for a session",
)
async def get_session(session_id: str) -> list[dict]:
    steps = get_agent_session(session_id)
    if not steps:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id!r} not found",
        )
    return steps
