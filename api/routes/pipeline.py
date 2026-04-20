"""
Pipeline management endpoints.

POST /api/v1/pipeline/run    — Trigger a full Medallion pipeline run
GET  /api/v1/pipeline/status — Last N pipeline run records
"""

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status

from api.dependencies import get_request_id
from audit.lineage_logger import get_pipeline_history
from core.logging import get_logger
from core.schemas import PipelineRunRequest, PipelineRunResponse

log = get_logger(__name__)
router = APIRouter(prefix="/pipeline", tags=["Pipeline"])

# ── In-memory run state (replace with Redis/DB in multi-worker deployment) ────
_last_run: dict = {}


def _run_pipeline_sync(skip_llm: bool, seed: bool) -> dict:
    """Runs the full pipeline synchronously (called in a background task)."""
    global _last_run
    _last_run = {"status": "running"}
    try:
        from pipelines.run_pipeline import main as run_pipe
        run_pipe(skip_llm=skip_llm, seed=seed)
        _last_run = {"status": "completed"}
        log.info("pipeline.background.completed")
    except Exception as exc:
        _last_run = {"status": "failed", "error": str(exc)}
        log.error("pipeline.background.failed", exc_info=True)


@router.post(
    "/run",
    response_model=PipelineRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Trigger a full Medallion ETL pipeline run",
    description=(
        "Starts Bronze -> Silver -> Gold -> VectorStore in a background task. "
        "Returns immediately with status='started'. Poll /pipeline/status to check progress."
    ),
)
async def run_pipeline(
    body: PipelineRunRequest,
    background_tasks: BackgroundTasks,
    request_id: Annotated[str, Depends(get_request_id)],
) -> PipelineRunResponse:
    if _last_run.get("status") == "running":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A pipeline run is already in progress.",
        )

    log.info(
        "pipeline.triggered",
        extra={"skip_llm": body.skip_llm, "seed": body.seed, "request_id": request_id},
    )
    background_tasks.add_task(_run_pipeline_sync, body.skip_llm, body.seed)
    return PipelineRunResponse(status="started")


@router.get(
    "/status",
    summary="Pipeline run history and current status",
)
async def pipeline_status(limit: int = 20) -> dict:
    history = get_pipeline_history(limit=limit)
    return {
        "current_run": _last_run,
        "history": history,
    }
