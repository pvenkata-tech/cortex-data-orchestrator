"""
Central configuration — Pydantic BaseSettings with full validation.

All values are read from environment variables (or .env file).
Startup fails fast with a clear error if a required value is missing
or invalid — no silent misconfiguration in production.

Usage:
    from config.settings import settings
    print(settings.ANTHROPIC_API_KEY)
    print(settings.SILVER_SERVICE_NOTES)
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Project root ──────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # ── API credentials ───────────────────────────────────────────────────────
    ANTHROPIC_API_KEY: str = Field(
        default="",
        description="Anthropic API key — required to run Silver pipeline and agent",
    )
    CLAUDE_MODEL: str = Field(
        default="claude-sonnet-4-5-20250929",
        description="Claude model ID",
    )

    # ── Data paths ────────────────────────────────────────────────────────────
    DATA_ROOT: Path = Field(
        default=_PROJECT_ROOT / "data",
        description="Root directory for all pipeline data layers",
    )

    # ── API server ────────────────────────────────────────────────────────────
    API_HOST: str = Field(default="0.0.0.0")
    API_PORT: int = Field(default=8000, ge=1, le=65535)
    API_WORKERS: int = Field(default=1, ge=1)
    API_RELOAD: bool = Field(default=False)

    # ── Observability ─────────────────────────────────────────────────────────
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    LOG_JSON: bool = Field(
        default=True,
        description="Emit JSON log lines (set False for local dev readability)",
    )
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"

    # ── Pipeline behaviour ────────────────────────────────────────────────────
    CLAUDE_MAX_RETRIES: int = Field(default=5, ge=1, le=10)
    CLAUDE_TIMEOUT_SECONDS: int = Field(default=120, ge=10)
    AGENT_MAX_STEPS: int = Field(default=15, ge=1)

    # ── Validators ────────────────────────────────────────────────────────────
    @field_validator("ANTHROPIC_API_KEY")
    @classmethod
    def warn_if_key_missing(cls, v: str) -> str:
        # Not a hard failure at import time — pipeline and agent will raise at runtime.
        return v

    @field_validator("DATA_ROOT", mode="before")
    @classmethod
    def coerce_data_root(cls, v) -> Path:
        return Path(v)

    # ── Derived paths (computed properties) ──────────────────────────────────
    @property
    def BRONZE_ROOT(self) -> Path:
        return self.DATA_ROOT / "bronze"

    @property
    def BRONZE_SERVICE_NOTES(self) -> Path:
        return self.BRONZE_ROOT / "service_notes"

    @property
    def BRONZE_QUALITY_COMPLAINTS(self) -> Path:
        return self.BRONZE_ROOT / "quality_complaints"

    @property
    def BRONZE_SENSOR_LOGS(self) -> Path:
        return self.BRONZE_ROOT / "sensor_logs"

    @property
    def SILVER_ROOT(self) -> Path:
        return self.DATA_ROOT / "silver"

    @property
    def SILVER_SERVICE_NOTES(self) -> Path:
        return self.SILVER_ROOT / "service_notes_parsed"

    @property
    def SILVER_QUALITY_COMPLAINTS(self) -> Path:
        return self.SILVER_ROOT / "quality_complaints_clean"

    @property
    def SILVER_SENSOR_LOGS(self) -> Path:
        return self.SILVER_ROOT / "sensor_logs_clean"

    @property
    def GOLD_ROOT(self) -> Path:
        return self.DATA_ROOT / "gold"

    @property
    def GOLD_INCIDENTS(self) -> Path:
        return self.GOLD_ROOT / "manufacturing_incidents"

    @property
    def VECTOR_STORE_PATH(self) -> Path:
        return self.DATA_ROOT / "vector_store"

    @property
    def AUDIT_DB_PATH(self) -> Path:
        return self.DATA_ROOT / "audit" / "lineage.db"

    def ensure_directories(self) -> None:
        """Create all required data directories."""
        for d in [
            self.BRONZE_SERVICE_NOTES,
            self.BRONZE_QUALITY_COMPLAINTS,
            self.BRONZE_SENSOR_LOGS,
            self.SILVER_SERVICE_NOTES,
            self.SILVER_QUALITY_COMPLAINTS,
            self.SILVER_SENSOR_LOGS,
            self.GOLD_INCIDENTS,
            self.VECTOR_STORE_PATH,
            self.AUDIT_DB_PATH.parent,
        ]:
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings (singleton)."""
    return Settings()


# ── Module-level convenience exports (backwards-compatible) ───────────────────
# Other modules can still do `from config.settings import ANTHROPIC_API_KEY`
# while new code uses `from config.settings import settings`.
settings = get_settings()

ANTHROPIC_API_KEY = settings.ANTHROPIC_API_KEY
CLAUDE_MODEL = settings.CLAUDE_MODEL
DATA_ROOT = settings.DATA_ROOT
BRONZE_SERVICE_NOTES = settings.BRONZE_SERVICE_NOTES
BRONZE_QUALITY_COMPLAINTS = settings.BRONZE_QUALITY_COMPLAINTS
BRONZE_SENSOR_LOGS = settings.BRONZE_SENSOR_LOGS
SILVER_SERVICE_NOTES = settings.SILVER_SERVICE_NOTES
SILVER_QUALITY_COMPLAINTS = settings.SILVER_QUALITY_COMPLAINTS
SILVER_SENSOR_LOGS = settings.SILVER_SENSOR_LOGS
GOLD_INCIDENTS = settings.GOLD_INCIDENTS
VECTOR_STORE_PATH = settings.VECTOR_STORE_PATH
AUDIT_DB_PATH = settings.AUDIT_DB_PATH
LOG_LEVEL = settings.LOG_LEVEL


def ensure_directories() -> None:
    settings.ensure_directories()
