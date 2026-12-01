"""Common normalized sample schema for all public dataset adapters.

Design rules:
- Every field that is absent from a dataset stays None; absence is never fabricated.
- raw_annotations always contains the original source annotations verbatim.
- normalized_fields contains adapter-interpreted key-value pairs.
- Pydantic v2 is used throughout; ``extra="forbid"`` is intentionally relaxed
  to ``extra="ignore"`` here so that adapters can pass richer dicts without
  schema churn.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DatasetSplit(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    UNKNOWN = "unknown"


class NormalizedBoundingBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates (x1, y1, x2, y2)."""

    model_config = ConfigDict(extra="ignore")

    x1: float = Field(ge=0)
    y1: float = Field(ge=0)
    x2: float = Field(ge=0)
    y2: float = Field(ge=0)
    page_number: int = Field(default=1, ge=1)

    @classmethod
    def from_xywh(cls, x: float, y: float, w: float, h: float, page: int = 1) -> "NormalizedBoundingBox":
        return cls(x1=x, y1=y, x2=x + w, y2=y + h, page_number=page)

    @classmethod
    def from_polygon(cls, points: list[list[float]], page: int = 1) -> "NormalizedBoundingBox":
        """Compute axis-aligned envelope of an arbitrary polygon."""
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return cls(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys), page_number=page)


class TextBlock(BaseModel):
    """One OCR ground-truth text region."""

    model_config = ConfigDict(extra="ignore")

    text: str
    bbox: NormalizedBoundingBox | None = None
    label: str | None = None          # Semantic label when available (e.g. "company", "total")
    confidence: float | None = Field(default=None, ge=0, le=1)


class NormalizedSample(BaseModel):
    """Dataset-agnostic representation of one labelled document sample.

    Fields that are absent from a specific dataset remain None.
    Never invent ground-truth labels for fields a dataset does not provide.
    """

    model_config = ConfigDict(extra="ignore")

    sample_id: str
    dataset_name: str
    source_image_path: str | None = None     # Relative path inside dataset root
    document_type: str | None = None         # Mapped to Doxis DocumentType string where possible
    split: DatasetSplit = DatasetSplit.UNKNOWN

    # Ground-truth text for OCR evaluation
    ocr_ground_truth: str | None = None      # Full concatenated ground-truth text
    text_blocks: list[TextBlock] = Field(default_factory=list)   # Block-level ground truth
    bounding_boxes: list[NormalizedBoundingBox] = Field(default_factory=list)  # All boxes (deduplicated)

    # Structured field ground truth for extraction evaluation
    normalized_fields: dict[str, Any] = Field(default_factory=dict)  # Canonical field names -> values

    # Original source annotations preserved verbatim
    raw_annotations: dict[str, Any] = Field(default_factory=dict)

    # Classification label (original dataset label string)
    classification_label: str | None = None

    # Optional extra context
    metadata: dict[str, Any] = Field(default_factory=dict)

    def available_fields(self) -> set[str]:
        """Return the set of fields that actually have a ground-truth value."""
        return {k for k, v in self.normalized_fields.items() if v is not None and str(v).strip()}

    def reference_text(self) -> str:
        """Full ground-truth transcription, falling back to the text blocks."""
        return self.ocr_ground_truth or " ".join(b.text for b in self.text_blocks)

    def doxis_label(self) -> str | None:
        """Ground-truth class in Doxis terms; None when the dataset has no class label."""
        return (self.document_type or self.classification_label) if self.classification_label else None

    def has_ocr_ground_truth(self) -> bool:
        return bool(self.reference_text())

    def has_field_ground_truth(self) -> bool:
        return bool(self.available_fields())

    def has_classification_ground_truth(self) -> bool:
        return self.classification_label is not None
