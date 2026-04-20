"""
FastAPI application — production REST service for the RCA Agent.

Endpoints:
  POST /api/v1/rca/analyze                   Run an agent RCA query
  GET  /api/v1/rca/sessions                  List recent sessions
  GET  /api/v1/rca/sessions/{id}             Session audit trail

  POST /api/v1/pipeline/run                  Trigger Medallion pipeline
  GET  /api/v1/pipeline/status               Pipeline run history

  GET  /api/v1/audit/pipeline                Data lineage history
  GET  /api/v1/audit/reports                 RCA report history
  GET  /api/v1/audit/sessions/{id}           Decision provenance

  GET  /api/v1/health                        Health check
  GET  /docs                                 Swagger UI
  GET  /redoc                                ReDoc

Run locally:
    uvicorn api.main:app --reload --port 8000
"""

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes import analyze, audit, pipeline
from config.settings import get_settings
from core.logging import configure_logging, get_logger
from core.schemas import HealthResponse

settings = get_settings()
configure_logging(level=settings.LOG_LEVEL, json_output=settings.LOG_JSON)
log = get_logger(__name__)


# ── Lifespan: startup / shutdown ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info(
        "app.startup",
        extra={
            "environment": settings.ENVIRONMENT,
            "claude_model": settings.CLAUDE_MODEL,
            "data_root": str(settings.DATA_ROOT),
        },
    )
    settings.ensure_directories()
    yield
    log.info("app.shutdown")


# ── Application factory ───────────────────────────────────────────────────────
app = FastAPI(
    title="Autonomous Quality & Reliability Agent",
    description=(
        "Agentic AI system for manufacturing Root Cause Analysis. "
        "Ingests PDF service notes and structured sensor logs, "
        "performs multi-step reasoning via LangGraph + Claude, "
        "and produces 5-Whys RCA reports with full audit trails."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── Middleware ────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.ENVIRONMENT != "production" else [],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next) -> Response:
    """Log every request with latency, method, path, and status code."""
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    t0 = time.monotonic()

    log.info(
        "http.request",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
        },
    )

    response = await call_next(request)

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    log.info(
        "http.response",
        extra={
            "request_id": request_id,
            "status_code": response.status_code,
            "elapsed_ms": elapsed_ms,
        },
    )
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-Ms"] = str(elapsed_ms)
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    log.error("unhandled_exception", exc_info=True, extra={"path": request.url.path})
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "type": type(exc).__name__},
    )


# ── Routes ────────────────────────────────────────────────────────────────────
app.include_router(analyze.router, prefix="/api/v1")
app.include_router(pipeline.router, prefix="/api/v1")
app.include_router(audit.router, prefix="/api/v1")


# ── Health check ──────────────────────────────────────────────────────────────
@app.get(
    "/api/v1/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Service health check",
)
async def health() -> HealthResponse:
    checks: dict[str, str] = {}
    overall = "healthy"

    # Check Gold table exists
    gold_parquet = settings.GOLD_INCIDENTS / "part-00000.parquet"
    checks["gold_table"] = "ok" if gold_parquet.exists() else "missing — run pipeline first"
    if not gold_parquet.exists():
        overall = "degraded"

    # Check vector store
    chroma_db = settings.VECTOR_STORE_PATH / "chroma.sqlite3"
    checks["vector_store"] = "ok" if chroma_db.exists() else "missing — run pipeline first"
    if not chroma_db.exists():
        overall = "degraded"

    # Check audit DB
    checks["audit_db"] = "ok" if settings.AUDIT_DB_PATH.exists() else "not yet initialised"

    # Check API key configured
    checks["anthropic_key"] = "configured" if settings.ANTHROPIC_API_KEY else "missing"
    if not settings.ANTHROPIC_API_KEY:
        overall = "degraded"

    return HealthResponse(status=overall, checks=checks, version="1.0.0")


@app.get("/", include_in_schema=False)
async def root():
    return {"service": "Autonomous Quality & Reliability Agent", "docs": "/docs"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.API_RELOAD,
        workers=settings.API_WORKERS,
        log_config=None,  # use our own structured logger
    )
