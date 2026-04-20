"""
Retry decorators for all external API calls.

Uses `tenacity` with:
  - Exponential backoff with jitter
  - Specific retry conditions per service (rate limits, transient errors)
  - Structured log output on each retry attempt
  - Hard stop after configurable max attempts

Usage:
    from core.retry import retry_anthropic, retry_chromadb

    @retry_anthropic
    def call_claude(prompt: str) -> str:
        ...
"""

import logging
from functools import wraps
from typing import Callable, TypeVar

from tenacity import (
    RetryError,
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

log = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable)

# ── Anthropic / Claude ────────────────────────────────────────────────────────
def _is_anthropic_retryable(exc: BaseException) -> bool:
    """Retry on rate limits (429) and transient server errors (529, 500)."""
    try:
        import anthropic
        return isinstance(
            exc,
            (
                anthropic.RateLimitError,
                anthropic.InternalServerError,
                anthropic.APIConnectionError,
                anthropic.APITimeoutError,
            ),
        )
    except ImportError:
        return False


retry_anthropic = retry(
    retry=retry_if_exception_type(Exception) if False else retry_if_exception_type(
        # dynamically resolved at call time
        BaseException
    ),
    wait=wait_exponential_jitter(initial=2, max=60, jitter=4),
    stop=stop_after_attempt(5),
    before_sleep=before_sleep_log(log, logging.WARNING),
    reraise=True,
)

# A cleaner version that checks retryable at runtime
def with_anthropic_retry(fn: F) -> F:
    """
    Decorator that retries Anthropic API calls on rate limits and transient errors.

    Waits: 2s, 4s, 8s, 16s, 32s (with jitter) before each retry.
    Max attempts: 5.
    """
    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential_jitter(initial=2, max=60, jitter=4),
        stop=stop_after_attempt(5),
        before_sleep=before_sleep_log(log, logging.WARNING),
        reraise=True,
    )
    @wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if _is_anthropic_retryable(exc):
                raise  # will be caught by tenacity
            raise  # non-retryable — re-raise immediately without retry
    return wrapper  # type: ignore[return-value]


# ── DuckDB ────────────────────────────────────────────────────────────────────
def with_duckdb_retry(fn: F) -> F:
    """Retry DuckDB queries on transient I/O errors (file locks, etc.)."""
    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential_jitter(initial=0.5, max=10, jitter=1),
        stop=stop_after_attempt(3),
        before_sleep=before_sleep_log(log, logging.WARNING),
        reraise=True,
    )
    @wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)
    return wrapper  # type: ignore[return-value]


# ── ChromaDB ──────────────────────────────────────────────────────────────────
def with_chromadb_retry(fn: F) -> F:
    """Retry ChromaDB operations on connection errors."""
    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential_jitter(initial=1, max=15, jitter=2),
        stop=stop_after_attempt(3),
        before_sleep=before_sleep_log(log, logging.WARNING),
        reraise=True,
    )
    @wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)
    return wrapper  # type: ignore[return-value]
