# ── Stage 1: base — Java 17 + all Python deps ────────────────────────────────
# Single requirements.txt covers prod, dev/test tools, and PySpark.
# Java is installed here so PySpark works in every stage (test & production).
FROM python:3.11-slim AS base

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    default-jre-headless \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/default-java
ENV PATH="${JAVA_HOME}/bin:${PATH}"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


# ── Stage 2: test ─────────────────────────────────────────────────────────────
# Used by `docker compose run --rm test` and CI.  Same image as production so
# tests exercise the exact same environment.
FROM base AS test

COPY . .

CMD ["pytest", "tests/", "--tb=short", "-q", \
     "--cov=.", "--cov-report=term-missing", "--cov-fail-under=70"]


# ── Stage 3: production ────────────────────────────────────────────────────────
FROM base AS production

RUN groupadd -r appgroup && useradd -r -g appgroup -d /app -s /sbin/nologin appuser

COPY --chown=appuser:appgroup . .

RUN mkdir -p data/bronze data/silver data/gold data/vector_store data/audit && \
    chown -R appuser:appgroup data/

USER appuser

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "api.main:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--no-access-log"]
