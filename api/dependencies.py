"""
FastAPI dependency injection providers.

Centralises creation of shared resources so they are constructed once
(or per-request where appropriate) and injected cleanly into route handlers.
"""

import uuid
from functools import lru_cache

from fastapi import Header, Request

from audit.lineage_logger import AgentAuditLogger
from config.settings import get_settings
from core.logging import get_logger, set_request_context

log = get_logger(__name__)


def get_request_id(x_request_id: str = Header(default="")) -> str:
    """Extract or generate a request ID from the X-Request-ID header."""
    rid = x_request_id or str(uuid.uuid4())
    set_request_context(request_id=rid)
    return rid


def get_audit_logger(request_id: str = "") -> AgentAuditLogger:
    """Create a fresh AgentAuditLogger for each request."""
    session_id = str(uuid.uuid4())
    set_request_context(session_id=session_id)
    return AgentAuditLogger(session_id=session_id)
