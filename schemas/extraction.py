"""Output contract for the document-intelligence (Developer A) module."""

from typing import Any, Literal
from pydantic import Field
from schemas.common import BoundingBox, DocumentType, DoxisBaseModel, EvidenceSpan


class OCRTextBlock(DoxisBaseModel):
    text: str
    confidence: float | None = Field(default=None, ge=0, le=1)
    bbox: BoundingBox | None = None


class PageExtraction(DoxisBaseModel):
    page_number: int = Field(ge=1)
    text: str = ""
    text_blocks: list[OCRTextBlock] = Field(default_factory=list)
    ocr_engine: str | None = None
    preprocessing_applied: list[str] = Field(default_factory=list)


class ExtractedField(DoxisBaseModel):
    value: Any = None
    confidence: float | None = Field(default=None, ge=0, le=1, description="Model/extraction confidence estimate; not an authenticity score.")
    page_number: int | None = Field(default=None, ge=1)
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    extraction_method: str = "ocr_llm"
    needs_review: bool = False


class ExtractionResult(DoxisBaseModel):
    schema_version: Literal["1.0"] = "1.0"
    filename: str
    source_file_hash: str = Field(min_length=64, max_length=64, description="SHA-256 hex digest of the original uploaded file.")
    document_type: DocumentType = DocumentType.GENERAL
    page_count: int = Field(ge=1)
    extracted_fields: dict[str, ExtractedField] = Field(default_factory=dict)
    pages: list[PageExtraction] = Field(default_factory=list)
    raw_text: str = ""
    model_name: str | None = None
    warnings: list[str] = Field(default_factory=list)
