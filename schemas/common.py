"""Common types shared by extraction and verification modules."""

from enum import Enum
from pydantic import BaseModel, ConfigDict, Field, model_validator


class DoxisBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DocumentType(str, Enum):
    GENERAL = "general"
    INVOICE = "invoice"
    RENTAL_AGREEMENT = "rental_agreement"
    CERTIFICATE = "certificate"
    APPLICATION = "application"
    ACADEMIC_MARKSHEET = "academic_marksheet"
    IDENTITY_DOCUMENT = "identity_document"
    OTHER = "other"


class FindingSeverity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class CheckStatus(str, Enum):
    PASS = "pass"
    MISMATCH = "mismatch"
    MISSING = "missing"
    UNREADABLE = "unreadable"
    NOT_APPLICABLE = "not_applicable"
    NEEDS_REVIEW = "needs_review"


class BoundingBox(DoxisBaseModel):
    """Pixel coordinates: x1, y1, x2, y2, relative to the original page image."""
    x1: float = Field(ge=0)
    y1: float = Field(ge=0)
    x2: float = Field(ge=0)
    y2: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_dimensions(self):
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError("BoundingBox coordinates must satisfy x2 >= x1 and y2 >= y1")
        return self


class EvidenceSpan(DoxisBaseModel):
    page_number: int = Field(ge=1)
    text: str = ""
    bbox: BoundingBox | None = None
    source: str = Field(default="ocr", description="Where the evidence came from, e.g. ocr, qr, metadata, reviewer.")
