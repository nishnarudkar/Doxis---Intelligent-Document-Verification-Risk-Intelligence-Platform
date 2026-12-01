"""Annotation normalization utilities shared across all adapters.

Responsibilities:
- Whitespace normalisation for OCR text comparisons
- Numeric value normalisation (strip currency symbols, normalise separators)
- Date normalisation to ISO-8601 where unambiguous
- Label mapping between dataset-specific strings and Doxis DocumentType values
"""

from __future__ import annotations

from schemas.common import DocumentType
from utils.values import (  # noqa: F401  (re-exported for adapters and metrics)
    canonical_value, field_key, normalize_amount, normalize_date, normalize_text, normalize_text_for_comparison,
)


# ---------------------------------------------------------------------------
# Document type label mapping
# ---------------------------------------------------------------------------

_LABEL_MAP: dict[str, DocumentType] = {
    # FUNSD
    "form": DocumentType.APPLICATION,
    # SROIE / CORD
    "receipt": DocumentType.INVOICE,
    "invoice": DocumentType.INVOICE,
    # MIDV-500
    "id": DocumentType.IDENTITY_DOCUMENT,
    "passport": DocumentType.IDENTITY_DOCUMENT,
    "id card": DocumentType.IDENTITY_DOCUMENT,
}


def map_dataset_label_to_document_type(label: str | None) -> DocumentType | None:
    """Map a dataset-specific label string to a Doxis DocumentType, or None if unknown."""
    if not label:
        return None
    normalised = label.strip().lower()
    return _LABEL_MAP.get(normalised)
