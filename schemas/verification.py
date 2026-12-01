"""Output contract for visual, forensic and risk verification (Developer B)."""

from typing import Any, Literal
from pydantic import Field
from schemas.common import BoundingBox, CheckStatus, DoxisBaseModel, FindingSeverity


class DetectionResult(DoxisBaseModel):
    element: Literal["qr", "barcode", "stamp", "signature"]
    detected: bool
    page_number: int | None = Field(default=None, ge=1)
    bbox: BoundingBox | None = None
    decoded_data: str | None = None
    method: str
    confidence: float | None = Field(default=None, ge=0, le=1)
    notes: list[str] = Field(default_factory=list)


class ForensicMetadata(DoxisBaseModel):
    metadata_available: bool = False
    creation_date: str | None = None
    modification_date: str | None = None
    creator: str | None = None
    producer: str | None = None
    page_count: int | None = Field(default=None, ge=1)
    file_size_bytes: int | None = Field(default=None, ge=0)
    encrypted: bool | None = None
    sha256: str | None = None
    indicators: list[str] = Field(default_factory=list)


class VerificationCheck(DoxisBaseModel):
    check_name: str
    status: CheckStatus
    severity: FindingSeverity = FindingSeverity.INFO
    description: str
    page_number: int | None = Field(default=None, ge=1)
    evidence: dict[str, Any] = Field(default_factory=dict)
    rule_id: str | None = None


class RiskContribution(DoxisBaseModel):
    rule_id: str
    points: int = Field(ge=0, le=100)
    severity: FindingSeverity
    reason: str
    related_check: str | None = None


class RiskAssessment(DoxisBaseModel):
    score: int = Field(ge=0, le=100)
    category: Literal["low", "moderate", "high", "critical"]
    contributions: list[RiskContribution] = Field(default_factory=list)
    explanation: str
    is_fraud_probability: Literal[False] = False


class VerificationResult(DoxisBaseModel):
    schema_version: Literal["1.0"] = "1.0"
    source_file_hash: str = Field(min_length=64, max_length=64)
    detections: list[DetectionResult] = Field(default_factory=list)
    forensics: ForensicMetadata = Field(default_factory=ForensicMetadata)
    checks: list[VerificationCheck] = Field(default_factory=list)
    risk_assessment: RiskAssessment | None = None
    warnings: list[str] = Field(default_factory=list)
