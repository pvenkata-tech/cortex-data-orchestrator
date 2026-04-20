.PHONY: build test lint security dev down logs shell help

# ── Build ─────────────────────────────────────────────────────────────────────
build:
	docker compose build

build-test:
	docker compose build test

# ── Test (same environment as CI) ────────────────────────────────────────────
test:
	docker compose run --rm test

test-file:
	docker compose run --rm test pytest $(FILE) -v

# ── Lint & type-check ─────────────────────────────────────────────────────────
lint:
	docker compose run --rm test ruff check . --output-format=github
	docker compose run --rm test ruff format --check .
	docker compose run --rm test mypy core/ config/ --ignore-missing-imports

lint-fix:
	docker compose run --rm test ruff check . --fix
	docker compose run --rm test ruff format .

# ── Security ──────────────────────────────────────────────────────────────────
security:
	docker compose run --rm test bandit -r . -x tests/,data/ -ll

# ── Application ───────────────────────────────────────────────────────────────
dev:
	docker compose up rca-agent

down:
	docker compose down

logs:
	docker compose logs -f rca-agent

shell:
	docker compose run --rm test bash

# ── Help ──────────────────────────────────────────────────────────────────────
help:
	@echo "Usage: make <target>"
	@echo ""
	@echo "  build        Build all Docker images"
	@echo "  test         Run full test suite inside Docker"
	@echo "  test-file    Run a single test file: make test-file FILE=tests/test_api.py"
	@echo "  lint         Run ruff + mypy inside Docker"
	@echo "  lint-fix     Auto-fix lint issues"
	@echo "  security     Run bandit security scan"
	@echo "  dev          Start the API service"
	@echo "  down         Stop all services"
	@echo "  logs         Tail API logs"
	@echo "  shell        Open a bash shell in the test container"
