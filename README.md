# Autonomous Quality & Reliability Agent

An agentic AI system that ingests unstructured PDF quality reports and structured machine logs to automatically perform **Root Cause Analysis (RCA)** and suggest corrective actions for manufacturing failures.

## Architecture

```
Bronze (Raw)          Silver (Refined)          Gold (Business)
┌─────────────┐       ┌──────────────────┐       ┌───────────────────┐
│ PDF Service │  ───► │ Claude 3.5 Sonnet│  ───► │                   │
│ Notes (.txt)│       │ Schema-on-Read   │       │  manufacturing_   │
├─────────────┤       ├──────────────────┤       │  incidents        │
│ Quality     │  ───► │ Pandas Clean +   │  ───► │  (Delta Lake)     │
│ Complaints  │       │ Defect Rate KPI  │       │                   │
│ (.csv)      │       ├──────────────────┤       │  Sensor readings  │
├─────────────┤       │ Sensor Log       │  ───► │  + Complaints +   │
│ Sensor Logs │  ───► │ Dedup + Sort     │       │  Service Notes    │
│ (.json)     │       └──────────────────┘       └───────────────────┘
└─────────────┘
```

## Agentic AI Core

Built with **LangGraph** (ReAct pattern) and **Claude 3.5 Sonnet**:

```
User Question
     │
     ▼
  [Agent] ─ Reasons about which tool to call
     │
     ├── query_delta_lake        NL→SQL via Claude → DuckDB query
     ├── detect_anomalies        Isolation Forest on sensor time-series
     ├── search_maintenance_docs ChromaDB vector search over PDF notes
     └── perform_rca_analysis    5-Whys Chain-of-Thought via Claude
     │
     ▼
  Final RCA Report (logged to SQLite audit DB)
```

## Tech Stack

| Component | Technology | Role |
|-----------|------------|------|
| Data Pipelines | Pandas + PyArrow | Process manufacturing logs (Spark-equivalent locally) |
| Storage | Delta Lake (delta-rs) + Parquet | ACID transactions, time travel, versioning |
| Intelligence | Claude 3.5 Sonnet | Tool calling, schema-on-read, RCA reasoning |
| Vector DB | ChromaDB | Semantic search over PDF service notes |
| ML | Scikit-learn Isolation Forest | Anomaly detection for sensor spikes |
| Agent Framework | LangGraph | Multi-step tool-use reasoning graph |
| SQL Engine | DuckDB | In-process SQL over Gold Delta table |
| Audit Trail | SQLite | Data lineage + agent decision provenance |
| Runtime | Docker + Java 17 | Identical environment for dev, test, and production |

## Quick Start

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running
- An Anthropic API key

### 1. Configure environment

```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

### 2. Build the Docker image

```bash
make build
# or: docker compose build
```

### 3. Run tests (verify your environment)

```bash
make test
# or: docker compose run --rm test
```

### 4. Start the API

```bash
make dev
# or: docker compose up rca-agent
# API available at http://localhost:8000
```

### 5. Ask the agent

```bash
# Via CLI inside the container
docker compose run --rm test python main.py ask "Why did Assembly Line A see a spike in defects in early April 2026?"
docker compose run --rm test python main.py ask "Were there sensor anomalies on MDU-A01 around April 1st?"
docker compose run --rm test python main.py ask "What caused the emergency shutdown on Line-B in April?"
```

### 6. Run the demo

```bash
docker compose run --rm test python main.py demo
docker compose run --rm test python main.py demo 2
```

### 7. View audit trail

```bash
docker compose run --rm test python main.py audit
```

## Docker Environment

All development, testing, and production runs use the **same Docker image** — eliminating "works on my machine" issues. Java 17 is bundled in the image so PySpark works out of the box without any local Java installation.

### Dockerfile stages

| Stage | Purpose | Used by |
|-------|---------|---------|
| `base` | Java 17 + all Python deps | shared base for test & production |
| `test` | Runs pytest, ruff, mypy, bandit | `make test`, CI |
| `production` | Non-root user, uvicorn server | `docker compose up` |

### Make targets

```bash
make build          # Build all Docker images
make test           # Run full test suite (same as CI)
make test-file FILE=tests/test_api.py   # Run a single test file
make lint           # Run ruff + mypy
make lint-fix       # Auto-fix lint issues
make security       # Run bandit security scan
make dev            # Start the API service
make down           # Stop all services
make logs           # Tail API logs
make shell          # Open bash shell in the test container
```

## Project Structure

```
├── Dockerfile               Multi-stage: base → test → production
├── docker-compose.yml       Services: test, pipeline-init, rca-agent
├── Makefile                 Developer shortcuts (make test, make dev, etc.)
├── requirements.txt         All deps: prod + test/lint + PySpark (single file)
├── pyproject.toml           Ruff, mypy, and pytest configuration
├── .github/workflows/ci.yml CI: lint, test, security — all run inside Docker
├── config/                  Settings and path configuration
├── data/
│   ├── bronze/              Raw ingested files (service notes, CSV, JSON)
│   ├── silver/              Cleaned Delta Lake tables (Parquet + _delta_log)
│   ├── gold/                Unified manufacturing_incidents table
│   ├── vector_store/        ChromaDB persistent vector store
│   └── seeds/               Synthetic data generator
├── pipelines/
│   ├── bronze_ingestion.py  Raw file registration + manifest
│   ├── silver_refinement.py Claude PDF parsing + data cleaning
│   ├── gold_unification.py  DuckDB JOIN into Gold table
│   ├── run_pipeline.py      Orchestrator (Bronze→Silver→Gold→VectorStore)
│   └── spark/               PySpark variants of each pipeline stage
├── agent/
│   ├── graph.py             LangGraph ReAct agent
│   ├── state.py             Agent state TypedDict
│   ├── prompts.py           System prompts
│   └── tools/
│       ├── sql_tool.py      NL→SQL→DuckDB query tool
│       ├── anomaly_tool.py  Isolation Forest anomaly detection
│       ├── rca_tool.py      5-Whys RCA via Claude
│       └── vector_search_tool.py  ChromaDB semantic search
├── api/
│   ├── main.py              FastAPI application
│   ├── dependencies.py      Shared FastAPI dependencies
│   └── routes/              analyze, audit, pipeline endpoints
├── vector_store/
│   └── embeddings.py        ChromaDB build + query interface
├── audit/
│   └── lineage_logger.py    SQLite-backed data lineage + audit trail
├── core/
│   ├── logging.py           Structured JSON logging
│   ├── retry.py             Tenacity retry/backoff decorator
│   └── schemas.py           Shared Pydantic models
└── main.py                  CLI entry point
```

## CI / CD

Every push triggers the GitHub Actions pipeline:

1. **Build** — Docker test image built and cached via GitHub Actions cache
2. **Lint** — `ruff` + `mypy` run inside the cached Docker image
3. **Test** — `pytest` with coverage ≥ 70% run inside the same image
4. **Security** — `bandit` static security scan inside the same image
5. **Docker build check** — production image built (main/develop only)

All CI jobs use the **same Docker image**, so CI failures reproduce exactly on your local machine with `make test`.

## Design Decisions

**Why a single `requirements.txt`?**
All dependencies — production, testing, linting, and PySpark — live in one file. The Docker image is the environment boundary, not the requirements file. This means every developer, every CI run, and every production deploy uses the exact same set of installed packages with no drift.

**Why Java 17 in the base image?**
PySpark requires a JVM at runtime. Rather than maintaining a separate Spark image or asking developers to install Java locally, it is baked into the Docker base stage. The `base` stage is shared by both `test` and `production`, so Spark pipelines can be tested with zero additional setup.

**Why multi-stage Dockerfile?**
The `test` stage is used by developers and CI. The `production` stage runs as a non-root user and serves the API. Both are built from the same `base`, so the only difference between what you test and what you ship is the entrypoint. No surprises in production.

**Why audit trails?**
Manufacturing environments operate under traceability standards (IATF 16949, ISO 13485). Every agent decision, tool call, and pipeline run is logged with timestamps and provenance so the system's conclusions can be reviewed, challenged, or reproduced after the fact.

**Why Isolation Forest for anomaly detection?**
Sensor data in manufacturing is continuous and largely unlabelled. Isolation Forest works well on high-dimensional time-series without requiring labelled failure examples, making it practical in environments where historical fault data is sparse or inconsistently tagged.

**Why ChromaDB for vector search?**
Service notes and maintenance reports are unstructured text. Rather than keyword search, semantic similarity lets the agent retrieve contextually relevant documents even when the terminology differs — important in a domain with varied technician language.
