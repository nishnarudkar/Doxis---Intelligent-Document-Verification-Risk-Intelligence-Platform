"""Shared Pydantic contracts for Doxis modules."""

from schemas.common import BoundingBox, DocumentType, EvidenceSpan, FindingSeverity
from schemas.extraction import ExtractedField, ExtractionResult, OCRTextBlock, PageExtraction
from schemas.verification import (
    DetectionResult,
    ForensicMetadata,
    RiskAssessment,
    RiskContribution,
    VerificationCheck,
    VerificationResult,
)

__all__ = [
    "BoundingBox", "DocumentType", "EvidenceSpan", "FindingSeverity",
    "ExtractedField", "ExtractionResult", "OCRTextBlock", "PageExtraction",
    "DetectionResult", "ForensicMetadata", "RiskAssessment",
    "RiskContribution", "VerificationCheck", "VerificationResult",
]
