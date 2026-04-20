"""
Structured JSON logging for production observability.

Every log entry includes:
  - timestamp (ISO-8601 UTC)
  - level, logger name, message
  - service metadata (environment, version)
  - request_id / session_id when available (via contextvars)
  - exc_info on errors

Usage:
    from core.logging import get_logger
    log = get_logger(__name__)
    log.info("pipeline.started", stage="bronze", input_path="/data/bronze")
    log.error("api.error", exc_info=True, status_code=500)
"""

import json
import logging
import sys
import traceback
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

# Context vars — set once per request/session, automatically included in every log line
_request_id: ContextVar[str] = ContextVar("request_id", default="")
_session_id: ContextVar[str] = ContextVar("session_id", default="")

SERVICE_NAME = "autonomous-quality-reliability-agent"
SERVICE_VERSION = "1.0.0"


def set_request_context(request_id: str = "", session_id: str = "") -> None:
    """Call at the start of each API request or agent session."""
    if request_id:
        _request_id.set(request_id)
    if session_id:
        _session_id.set(session_id)


class _JSONFormatter(logging.Formatter):
    """Formats every log record as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "service": SERVICE_NAME,
            "version": SERVICE_VERSION,
        }

        # Inject context vars
        if rid := _request_id.get():
            entry["request_id"] = rid
        if sid := _session_id.get():
            entry["session_id"] = sid

        # Extra fields attached via log.info("msg", extra={...}) or structlog-style kwargs
        for key, val in record.__dict__.items():
            if key not in {
                "name", "msg", "args", "levelname", "levelno", "pathname",
                "filename", "module", "exc_info", "exc_text", "stack_info",
                "lineno", "funcName", "created", "msecs", "relativeCreated",
                "thread", "threadName", "processName", "process", "message",
                "taskName",
            } and not key.startswith("_"):
                entry[key] = val

        # Exception details
        if record.exc_info:
            entry["exception"] = {
                "type": record.exc_info[0].__name__ if record.exc_info[0] else None,
                "message": str(record.exc_info[1]),
                "traceback": traceback.format_exception(*record.exc_info),
            }

        return json.dumps(entry, default=str)


def configure_logging(level: str = "INFO", json_output: bool = True) -> None:
    """
    Configure root logger.  Call once at application startup.

    Args:
        level:       Logging level string (DEBUG / INFO / WARNING / ERROR).
        json_output: If True, emit JSON lines (production).
                     If False, emit human-readable text (local dev).
    """
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove any existing handlers (avoid duplicate output)
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    if json_output:
        handler.setFormatter(_JSONFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        )
    root.addHandler(handler)

    # Silence noisy third-party loggers
    for noisy in ("httpx", "httpcore", "chromadb", "urllib3", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a logger pre-configured for structured output."""
    return logging.getLogger(name)
