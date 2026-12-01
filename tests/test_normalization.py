"""Unit tests for normalization utilities and schema."""

from __future__ import annotations

import pytest

from public_datasets.normalization.normalize_annotations import (
    normalize_text,
    normalize_text_for_comparison,
    normalize_amount,
    normalize_date,
    map_dataset_label_to_document_type,
)
from public_datasets.normalization.schema import (
    NormalizedBoundingBox,
    NormalizedSample,
    TextBlock,
    DatasetSplit,
)
from schemas.common import DocumentType


# ---------------------------------------------------------------------------
# normalize_text
# ---------------------------------------------------------------------------

def test_normalize_text_collapses_whitespace():
    assert normalize_text("  hello   world  ") == "hello world"


def test_normalize_text_handles_none():
    assert normalize_text(None) == ""


def test_normalize_text_unicode_nfkc():
    # Full-width space should be normalised
    assert normalize_text("hello\u3000world") == "hello world"


# ---------------------------------------------------------------------------
# normalize_text_for_comparison
# ---------------------------------------------------------------------------

def test_comparison_lowercases():
    assert normalize_text_for_comparison("HELLO") == "hello"


def test_comparison_strips_punctuation():
    assert normalize_text_for_comparison("hello, world!") == "hello world"


# ---------------------------------------------------------------------------
# normalize_amount
# ---------------------------------------------------------------------------

def test_normalize_amount_strips_currency():
    assert normalize_amount("$1,234.56") == "1234.56"


def test_normalize_amount_euro():
    assert normalize_amount("€99.90") == "99.90"


def test_normalize_amount_none():
    assert normalize_amount(None) is None


def test_normalize_amount_plain_number():
    assert normalize_amount("42.00") == "42.00"


# ---------------------------------------------------------------------------
# normalize_date
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("2023-06-15", "2023-06-15"),
    ("15/06/2023", "2023-06-15"),
    ("15-06-2023", "2023-06-15"),
    ("1 Jan 2024", "2024-01-01"),
    ("January 1, 2024", "2024-01-01"),
    ("Jan 15, 2024", "2024-01-15"),
])
def test_normalize_date_known_formats(raw, expected):
    assert normalize_date(raw) == expected


def test_normalize_date_unrecognised_returns_none():
    assert normalize_date("not-a-date") is None


def test_normalize_date_none_input():
    assert normalize_date(None) is None


# ---------------------------------------------------------------------------
# map_dataset_label_to_document_type
# ---------------------------------------------------------------------------

def test_map_form_to_application():
    assert map_dataset_label_to_document_type("form") == DocumentType.APPLICATION


def test_map_receipt_to_invoice():
    assert map_dataset_label_to_document_type("receipt") == DocumentType.INVOICE


def test_map_id_to_identity_document():
    assert map_dataset_label_to_document_type("id") == DocumentType.IDENTITY_DOCUMENT


def test_map_unknown_label_returns_none():
    assert map_dataset_label_to_document_type("unknown_xyz") is None


def test_map_none_returns_none():
    assert map_dataset_label_to_document_type(None) is None


# ---------------------------------------------------------------------------
# NormalizedBoundingBox
# ---------------------------------------------------------------------------

def test_bbox_from_xywh():
    b = NormalizedBoundingBox.from_xywh(10, 20, 100, 50)
    assert b.x1 == 10
    assert b.y1 == 20
    assert b.x2 == 110
    assert b.y2 == 70


def test_bbox_from_polygon():
    points = [[0, 0], [100, 0], [100, 50], [0, 50]]
    b = NormalizedBoundingBox.from_polygon(points)
    assert b.x1 == 0
    assert b.x2 == 100
    assert b.y2 == 50


# ---------------------------------------------------------------------------
# NormalizedSample helpers
# ---------------------------------------------------------------------------

def test_sample_available_fields_excludes_none():
    s = NormalizedSample(
        sample_id="s1",
        dataset_name="test",
        normalized_fields={"name": "Alice", "date": None},
    )
    assert s.available_fields() == {"name"}


def test_sample_has_ocr_ground_truth_with_text():
    s = NormalizedSample(
        sample_id="s1",
        dataset_name="test",
        ocr_ground_truth="some text",
    )
    assert s.has_ocr_ground_truth() is True


def test_sample_has_ocr_ground_truth_with_blocks():
    s = NormalizedSample(
        sample_id="s1",
        dataset_name="test",
        text_blocks=[TextBlock(text="hello")],
    )
    assert s.has_ocr_ground_truth() is True


def test_sample_no_ocr_ground_truth():
    s = NormalizedSample(sample_id="s1", dataset_name="test")
    assert s.has_ocr_ground_truth() is False


def test_sample_has_classification_ground_truth():
    s = NormalizedSample(sample_id="s1", dataset_name="test", classification_label="form")
    assert s.has_classification_ground_truth() is True


def test_sample_missing_classification_label():
    s = NormalizedSample(sample_id="s1", dataset_name="test")
    assert s.has_classification_ground_truth() is False
