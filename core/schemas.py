"""
Pydantic data schemas for validation at every pipeline boundary.

Each layer (Bronze → Silver → Gold) has a schema that validates incoming
data before it is processed.  Validation errors surface early — a row that
fails Bronze validation never corrupts the Silver table.

In production these schemas are also used:
  - As FastAPI request/response models (imported by api/schemas.py)
  - As documentation anchors for the data dictionary
  - As the basis for automated data quality checks
"""

from datetime import date, datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ── Bronze layer ──────────────────────────────────────────────────────────────
class BronzeServiceNote(BaseModel):
    """Raw service note file metadata registered during Bronze ingestion."""

    source_file: str
    file_name: str
    data_type: Literal["service_note"] = "service_note"
    format: str
    size_bytes: int = Field(gt=0)
    sha256_prefix: str = Field(min_length=8)
    line_count: int = Field(ge=0)
    ingested_at: str


class BronzeQualityComplaint(BaseModel):
    """Raw quality complaint CSV metadata."""

    source_file: str
    file_name: str
    data_type: Literal["quality_complaint"] = "quality_complaint"
    format: str
    size_bytes: int = Field(gt=0)
    sha256_prefix: str
    row_count: int = Field(ge=0)
    column_count: int = Field(gt=0)
    columns: list[str]
    ingested_at: str


class BronzeSensorLog(BaseModel):
    """Raw SCADA JSON sensor log metadata."""

    source_file: str
    file_name: str
    data_type: Literal["sensor_log"] = "sensor_log"
    format: str
    size_bytes: int = Field(gt=0)
    sha256_prefix: str
    record_count: int = Field(ge=0)
    machines: list[str]
    sensors: list[str]
    ingested_at: str


# ── Silver layer ──────────────────────────────────────────────────────────────
class SilverServiceNote(BaseModel):
    """Structured service note extracted by Claude from raw text."""

    sn_id: str = Field(min_length=5, pattern=r"^SN-\d{4}-\d{4}-\d{3,4}$")
    date: str  # YYYY-MM-DD
    plant: str
    line: str
    machine_id: str
    technician_name: str
    technician_id: str
    title: str = Field(min_length=5)
    root_cause_summary: str = Field(min_length=10)
    actions_taken: str        # pipe-delimited list
    parts_replaced: str       # pipe-delimited list
    defect_types_mentioned: str
    risk_level: Literal["Low", "Medium", "High", "Critical"]
    quality_impact: str
    source_file: str
    processed_at: str

    @field_validator("date")
    @classmethod
    def validate_date_format(cls, v: str) -> str:
        datetime.strptime(v, "%Y-%m-%d")
        return v


class SilverQualityComplaint(BaseModel):
    """Cleaned quality complaint row."""

    complaint_id: str
    date: str
    shift: Literal["Day", "Night"]
    plant: str
    line: str
    machine_id: str
    defect_type: str
    defect_count: int = Field(ge=0)
    total_inspected: int = Field(gt=0)
    inspector: str
    notes: str = ""
    defect_rate_pct: float = Field(ge=0.0, le=100.0)
    is_above_kpi: bool
    processed_at: str

    @model_validator(mode="after")
    def validate_defect_rate(self) -> "SilverQualityComplaint":
        expected = round(self.defect_count / self.total_inspected * 100, 2)
        if abs(self.defect_rate_pct - expected) > 0.1:
            raise ValueError(
                f"defect_rate_pct {self.defect_rate_pct} != "
                f"expected {expected} for complaint {self.complaint_id}"
            )
        return self


class SilverSensorReading(BaseModel):
    """Single cleaned sensor reading."""

    timestamp: datetime
    machine_id: str
    line: str
    plant: str
    sensor: str
    value: float = Field(ge=0.0)
    date: str
    hour: int = Field(ge=0, le=23)
    processed_at: str


# ── Gold layer ────────────────────────────────────────────────────────────────
class GoldIncident(BaseModel):
    """
    Unified incident record — one row per sensor reading, enriched with
    quality complaint and service note context.
    """

    timestamp: datetime
    date: str
    hour: int = Field(ge=0, le=23)
    plant: str
    line: str
    machine_id: str
    sensor: str
    sensor_value: float
    has_reading: bool

    # From quality complaints (nullable)
    defect_type: Optional[str] = None
    defect_count: Optional[int] = None
    defect_rate_pct: Optional[float] = None
    is_above_kpi: Optional[bool] = None

    # From service notes (nullable)
    sn_id: Optional[str] = None
    service_note_title: Optional[str] = None
    root_cause_summary: Optional[str] = None
    risk_level: Optional[str] = None

    has_complaint: bool
    has_service_note: bool
    unified_at: str


# ── API layer ─────────────────────────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    """Request body for POST /api/v1/rca/analyze."""

    question: str = Field(
        min_length=10,
        max_length=2000,
        description="Natural language RCA question",
        examples=["Why did Assembly Line A see a spike in defects in early April 2026?"],
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Reuse an existing audit session (optional)",
    )


class AnalyzeResponse(BaseModel):
    """Response body for POST /api/v1/rca/analyze."""

    session_id: str
    question: str
    answer: str
    step_count: int
    status: Literal["success", "error"] = "success"
    error: Optional[str] = None


class PipelineRunRequest(BaseModel):
    """Request body for POST /api/v1/pipeline/run."""

    skip_llm: bool = Field(
        default=False,
        description="Skip Claude service note parsing (offline mode)",
    )
    seed: bool = Field(
        default=True,
        description="Re-generate synthetic seed data before running",
    )


class PipelineRunResponse(BaseModel):
    """Response body for POST /api/v1/pipeline/run."""

    status: Literal["started", "completed", "failed"]
    results: Optional[dict] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    """Response body for GET /api/v1/health."""

    status: Literal["healthy", "degraded", "unhealthy"]
    checks: dict[str, str]
    version: str
