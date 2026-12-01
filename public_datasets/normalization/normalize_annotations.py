"""Annotation normalization utilities shared across all adapters.

Responsibilities:
- Whitespace normalisation for OCR text comparisons
- Numeric value normalisation (strip currency symbols, normalise separators)
- Date normalisation to ISO-8601 where unambiguous
- Label mapping between dataset-specific strings and Doxis DocumentType values
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from schemas.common import DocumentType


# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------

def normalize_text(text: str | None) -> str:
    """Collapse whitespace, strip leading/trailing space, lowercase."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_text_for_comparison(text: str | None) -> str:
    """Aggressive normalization for exact-match comparison."""
    if not text:
        return ""
    text = normalize_text(text).lower()
    # Remove punctuation that varies across datasets
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Numeric / currency normalisation
# ---------------------------------------------------------------------------

_CURRENCY_RE = re.compile(r"[$€£¥₹₩\u20ac\u00a3]")
_THOUSAND_SEP_RE = re.compile(r"(?<=\d)[,\s](?=\d{3}(?:\D|$))")


def normalize_amount(raw: Any) -> str | None:
    """Strip currency symbols, normalise decimal point, return string or None."""
    if raw is None:
        return None
    text = str(raw).strip()
    text = _CURRENCY_RE.sub("", text)
    text = _THOUSAND_SEP_RE.sub("", text)
    text = text.replace(",", ".")
    text = re.sub(r"\s+", "", text)
    return text if text else None


# ---------------------------------------------------------------------------
# Date normalisation
# ---------------------------------------------------------------------------

# Ordered from most specific to most ambiguous.
_DATE_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"^(\d{4})[/-](\d{2})[/-](\d{2})$"), "{y}-{m}-{d}"),          # yyyy-mm-dd
    (re.compile(r"^(\d{2})[/-](\d{2})[/-](\d{4})$"), "{d}-{m}-{y}"),          # dd-mm-yyyy or mm-dd-yyyy (ambiguous)
    (re.compile(r"^(\d{1,2})\s(\w+)\s(\d{4})$"), "dmy_text"),                  # 1 Jan 2024
    (re.compile(r"^(\w+)\s(\d{1,2}),?\s(\d{4})$"), "mdy_text"),                # Jan 1, 2024
]

_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}


def normalize_date(raw: Any) -> str | None:
    """Return ISO-8601 date string yyyy-mm-dd or None if unrecognised."""
    if raw is None:
        return None
    text = normalize_text(str(raw))
    for pattern, fmt in _DATE_PATTERNS:
        m = pattern.match(text)
        if not m:
            continue
        try:
            if fmt == "{y}-{m}-{d}":
                y, mo, d = m.group(1), m.group(2), m.group(3)
                return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"
            elif fmt == "{d}-{m}-{y}":
                # Treat as dd-mm-yyyy (European convention used by most of these datasets)
                d, mo, y = m.group(1), m.group(2), m.group(3)
                return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"
            elif fmt == "dmy_text":
                d, mo_text, y = m.group(1), m.group(2).lower()[:3], m.group(3)
                mo = _MONTH_MAP.get(mo_text)
                if mo:
                    return f"{int(y):04d}-{mo:02d}-{int(d):02d}"
            elif fmt == "mdy_text":
                mo_text, d, y = m.group(1).lower()[:3], m.group(2), m.group(3)
                mo = _MONTH_MAP.get(mo_text)
                if mo:
                    return f"{int(y):04d}-{mo:02d}-{int(d):02d}"
        except (ValueError, TypeError):
            continue
    return None  # Unrecognised format — do not guess


# ---------------------------------------------------------------------------
# Document type label mapping
# ---------------------------------------------------------------------------

_LABEL_MAP: dict[str, DocumentType] = {
    # FUNSD
    "form": DocumentType.APPLICATION,
    # SROIE / CORD
    "receipt": DocumentType.INVOICE,
    "invoice": DocumentType.INVOICE,
    # RVL-CDIP numeric classes
    "0": DocumentType.INVOICE,
    "1": DocumentType.OTHER,
    "2": DocumentType.OTHER,
    "3": DocumentType.APPLICATION,
    "4": DocumentType.OTHER,
    "5": DocumentType.OTHER,
    "6": DocumentType.OTHER,
    "7": DocumentType.OTHER,
    "8": DocumentType.OTHER,
    "9": DocumentType.OTHER,
    "10": DocumentType.OTHER,
    "11": DocumentType.OTHER,
    "12": DocumentType.OTHER,
    "13": DocumentType.OTHER,
    "14": DocumentType.OTHER,
    "15": DocumentType.OTHER,
    # MIDV-500
    "id": DocumentType.IDENTITY_DOCUMENT,
    "passport": DocumentType.IDENTITY_DOCUMENT,
    "id card": DocumentType.IDENTITY_DOCUMENT,
    # EPHOIE
    "exam": DocumentType.ACADEMIC_MARKSHEET,
    "academic": DocumentType.ACADEMIC_MARKSHEET,
}


def map_dataset_label_to_document_type(label: str | None) -> DocumentType | None:
    """Map a dataset-specific label string to a Doxis DocumentType, or None if unknown."""
    if not label:
        return None
    normalised = label.strip().lower()
    return _LABEL_MAP.get(normalised)
