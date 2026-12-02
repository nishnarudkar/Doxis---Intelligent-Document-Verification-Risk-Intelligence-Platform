"""Combined result contract consumed by the Streamlit UI and report exporter."""

from typing import Literal
from pydantic import Field
from schemas.common import DoxisBaseModel
from schemas.extraction import ExtractionResult
from schemas.verification import VerificationResult


class AnalysisReport(DoxisBaseModel):
    # 1.1 added review_actions. Reports written as 1.0 still load: the field defaults to empty.
    schema_version: Literal["1.0", "1.1"] = "1.1"
    filename: str
    source_file_hash: str = Field(min_length=64, max_length=64)
    extraction: ExtractionResult
    verification: VerificationResult
    generated_at: str | None = None
    review_recommendation: str = "Review findings before making a decision."
    # One concrete step per finding, most important first ("Investigate: ..." / "Review: ...").
    review_actions: list[str] = Field(default_factory=list)
