"""
FastAPI endpoint tests.

Uses httpx.AsyncClient with FastAPI's ASGITransport so no server
process is started — tests run in-process and are very fast.
"""

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from api.main import app

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def test_root(client):
    r = await client.get("/")
    assert r.status_code == 200
    assert "service" in r.json()


async def test_health_returns_200(client):
    r = await client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert "status" in body
    assert body["status"] in ("healthy", "degraded", "unhealthy")
    assert "checks" in body
    assert "version" in body


async def test_health_has_required_checks(client):
    r = await client.get("/api/v1/health")
    checks = r.json()["checks"]
    assert "gold_table" in checks
    assert "vector_store" in checks
    assert "anthropic_key" in checks


async def test_pipeline_status(client):
    r = await client.get("/api/v1/pipeline/status")
    assert r.status_code == 200
    body = r.json()
    assert "current_run" in body
    assert "history" in body


async def test_audit_pipeline(client):
    r = await client.get("/api/v1/audit/pipeline")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


async def test_audit_reports(client):
    r = await client.get("/api/v1/audit/reports")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


async def test_audit_session_not_found(client):
    r = await client.get("/api/v1/audit/sessions/nonexistent-id")
    assert r.status_code == 404


async def test_rca_sessions_empty(client):
    r = await client.get("/api/v1/rca/sessions")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


async def test_analyze_validation_too_short(client):
    r = await client.post("/api/v1/rca/analyze", json={"question": "short"})
    assert r.status_code == 422   # Pydantic validation error


async def test_request_id_header_propagated(client):
    r = await client.get("/api/v1/health", headers={"X-Request-ID": "test-req-123"})
    assert r.headers.get("X-Request-ID") == "test-req-123"


async def test_response_time_header_present(client):
    r = await client.get("/api/v1/health")
    assert "X-Response-Time-Ms" in r.headers
