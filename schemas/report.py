"""Combined result contract consumed by the Streamlit UI and report exporter."""

from typing import Literal
from pydantic import Field
from schemas.common import DoxisBaseModel
from schemas.extraction import ExtractionResult
from schemas.verification import VerificationResult


class AnalysisReport(DoxisBaseModel):
    schema_version: Literal["1.0"] = "1.0"
    filename: str
    source_file_hash: str = Field(min_length=64, max_length=64)
    extraction: ExtractionResult
    verification: VerificationResult
    generated_at: str | None = None
    review_recommendation: str = "Review findings before making a decision."
