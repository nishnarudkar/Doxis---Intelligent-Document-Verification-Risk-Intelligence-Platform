"""Unit tests for evaluation metrics and the evaluation runner."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from public_datasets.evaluation.ocr_metrics import (
    character_error_rate,
    word_error_rate,
    OCRMetricsSummary,
)
from public_datasets.evaluation.extraction_metrics import (
    exact_match,
    normalised_exact_match,
    token_f1,
    ExtractionMetricsSummary,
)
from public_datasets.evaluation.classification_metrics import ClassificationMetricsSummary
from public_datasets.evaluation.bbox_metrics import (
    Box,
    iou,
    detection_metrics,
    BBoxMetricsSummary,
)
from public_datasets.evaluation.evaluation_runner import evaluate_dataset
from public_datasets.evaluation.report_generator import to_json, to_csv, to_markdown, write_reports
from public_datasets.normalization.schema import NormalizedSample, NormalizedBoundingBox, TextBlock


# ---------------------------------------------------------------------------
# OCR metrics
# ---------------------------------------------------------------------------

def test_cer_identical_strings():
    assert character_error_rate("hello", "hello") == 0.0


def test_cer_complete_substitution():
    # "abc" vs "xyz" — 3 substitutions / 3 chars = 1.0
    assert character_error_rate("abc", "xyz") == 1.0


def test_cer_empty_reference_returns_none():
    assert character_error_rate("", "hello") is None
    assert character_error_rate(None, "hello") is None


def test_cer_empty_hypothesis():
    # 5 deletions / 5 chars = 1.0
    assert character_error_rate("hello", "") == 1.0


def test_wer_identical():
    assert word_error_rate("hello world", "hello world") == 0.0


def test_wer_one_substitution():
    # ["hello", "world"] vs ["hello", "earth"] — 1 substitution / 2 words = 0.5
    assert word_error_rate("hello world", "hello earth") == 0.5


def test_wer_empty_reference_returns_none():
    assert word_error_rate("", "hello") is None


def test_ocr_summary_aggregate():
    summary = OCRMetricsSummary()
    summary.add("hello world", "hello world")
    summary.add("foo bar", "foo baz")
    summary.add(None, "irrelevant")  # skipped
    assert summary.sample_count == 3
    assert summary.evaluated_count == 2
    assert summary.skipped_count == 1
    assert summary.mean_cer is not None
    assert summary.mean_wer is not None


# ---------------------------------------------------------------------------
# Extraction metrics
# ---------------------------------------------------------------------------

def test_exact_match_true():
    assert exact_match("Invoice 123", "Invoice 123") is True


def test_exact_match_false_on_case():
    assert exact_match("Invoice", "invoice") is False


def test_normalised_em_ignores_case():
    assert normalised_exact_match("Invoice", "invoice") is True


def test_normalised_em_ignores_punctuation():
    assert normalised_exact_match("hello, world!", "hello world") is True


def test_token_f1_perfect():
    p, r, f = token_f1("the cat sat", "the cat sat")
    assert f == 1.0


def test_token_f1_no_overlap():
    p, r, f = token_f1("hello world", "foo bar")
    assert f == 0.0


def test_token_f1_partial():
    p, r, f = token_f1("hello world", "hello earth")
    assert 0 < f < 1.0


def test_token_f1_both_empty():
    p, r, f = token_f1("", "")
    assert f == 1.0


def test_extraction_summary_skips_absent_reference():
    summary = ExtractionMetricsSummary(dataset_name="test")
    # Field "total" is absent from ground truth — should not be scored
    summary.add_sample({"company": "ACME"}, {"company": "ACME", "total": "99.00"})
    assert "company" in summary.per_field
    assert "total" not in summary.per_field


def test_extraction_summary_missing_prediction_counted_as_wrong():
    summary = ExtractionMetricsSummary(dataset_name="test")
    summary.add_sample({"company": "ACME"}, {})
    fm = summary.per_field["company"]
    assert fm.exact_match_count == 0


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------

def test_classification_accuracy_perfect():
    cls = ClassificationMetricsSummary()
    cls.add("form", "form")
    cls.add("invoice", "invoice")
    assert cls.accuracy == 1.0


def test_classification_accuracy_partial():
    cls = ClassificationMetricsSummary()
    cls.add("form", "form")
    cls.add("form", "invoice")   # wrong
    assert cls.accuracy == 0.5


def test_classification_skips_none_reference():
    cls = ClassificationMetricsSummary()
    cls.add(None, "form")
    assert cls.skipped_count == 1
    assert cls.evaluated_count == 0
    assert cls.accuracy is None


def test_classification_confusion_matrix():
    cls = ClassificationMetricsSummary()
    cls.add("form", "form")
    cls.add("form", "invoice")
    cls.add("invoice", "invoice")
    matrix = cls.confusion_matrix_dict()
    assert matrix["form"]["form"] == 1
    assert matrix["form"]["invoice"] == 1
    assert matrix["invoice"]["invoice"] == 1


def test_classification_per_class_metrics():
    cls = ClassificationMetricsSummary()
    for _ in range(3):
        cls.add("form", "form")
    cls.add("form", "invoice")
    per_class = cls.per_class_metrics()
    form_metrics = next(m for m in per_class if m["label"] == "form")
    assert form_metrics["tp"] == 3
    assert form_metrics["fn"] == 1


# ---------------------------------------------------------------------------
# Bounding-box metrics
# ---------------------------------------------------------------------------

def test_iou_identical_boxes():
    b = Box(0, 0, 100, 100)
    assert iou(b, b) == 1.0


def test_iou_no_overlap():
    a = Box(0, 0, 10, 10)
    b = Box(20, 20, 30, 30)
    assert iou(a, b) == 0.0


def test_iou_partial_overlap():
    a = Box(0, 0, 10, 10)
    b = Box(5, 5, 15, 15)
    score = iou(a, b)
    assert 0 < score < 1.0


def test_detection_metrics_perfect():
    boxes = [Box(0, 0, 10, 10), Box(20, 20, 30, 30)]
    result = detection_metrics(boxes, boxes, iou_threshold=0.5)
    assert result["tp"] == 2
    assert result["fp"] == 0
    assert result["fn"] == 0


def test_detection_metrics_no_predictions():
    boxes = [Box(0, 0, 10, 10)]
    result = detection_metrics(boxes, [], iou_threshold=0.5)
    assert result["tp"] == 0
    assert result["fn"] == 1
    assert result["recall"] == 0.0


def test_detection_metrics_no_gt():
    result = detection_metrics([], [], iou_threshold=0.5)
    assert result["precision"] is None
    assert result["recall"] is None


def test_bbox_summary_skips_no_gt_boxes():
    summary = BBoxMetricsSummary(iou_threshold=0.5)
    summary.add_sample([], [Box(0, 0, 10, 10)])
    assert summary.skipped_count == 1


# ---------------------------------------------------------------------------
# Evaluation runner (mock mode — no pipeline needed)
# ---------------------------------------------------------------------------

def _make_samples(n: int = 3) -> list[NormalizedSample]:
    samples = []
    for i in range(n):
        s = NormalizedSample(
            sample_id=f"test_{i}",
            dataset_name="test_dataset",
            ocr_ground_truth="hello world",
            text_blocks=[TextBlock(text="hello world")],
            normalized_fields={"field_a": "value_a"},
            classification_label="form",
            bounding_boxes=[
                NormalizedBoundingBox(x1=0, y1=0, x2=50, y2=20)
            ],
        )
        samples.append(s)
    return samples


def test_runner_mock_mode_runs_without_error():
    samples = _make_samples(3)
    result = evaluate_dataset(samples)
    assert result.total_samples == 3
    assert result.evaluated_samples == 3
    assert result.dataset_name == "test_dataset"


def test_runner_mock_mode_ocr_is_skipped_when_no_gt():
    samples = [NormalizedSample(sample_id="x", dataset_name="d")]
    result = evaluate_dataset(samples)
    assert result.ocr_metrics.skipped_count == 1


def test_runner_mock_mode_extraction_records_samples():
    samples = _make_samples(2)
    result = evaluate_dataset(samples)
    assert result.extraction_metrics is not None
    assert result.extraction_metrics.total_samples == 2


def test_runner_handles_empty_samples():
    result = evaluate_dataset([])
    assert "No samples" in result.warnings[0]


def test_runner_custom_predict_fn():
    samples = _make_samples(2)

    def my_predict(sample):
        return {
            "ocr_text": "hello world",
            "extracted_fields": {"field_a": "value_a"},
            "classification_label": "form",
            "bounding_boxes": [{"x1": 0, "y1": 0, "x2": 50, "y2": 20}],
        }

    result = evaluate_dataset(samples, predict_fn=my_predict)
    assert result.ocr_metrics.mean_cer == 0.0
    assert result.ocr_metrics.mean_wer == 0.0


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------

def test_json_report_is_valid_json():
    import json
    samples = _make_samples(2)
    result = evaluate_dataset(samples)
    text = to_json(result)
    data = json.loads(text)
    assert data["dataset_name"] == "test_dataset"
    assert "generated_at" in data


def test_csv_report_has_header():
    samples = _make_samples(2)
    result = evaluate_dataset(samples)
    csv_text = to_csv(result)
    assert csv_text.startswith("metric,value,notes")


def test_markdown_report_contains_summary():
    samples = _make_samples(2)
    result = evaluate_dataset(samples)
    md_text = to_markdown(result)
    assert "# Doxis Evaluation Report" in md_text
    assert "## Summary" in md_text


def test_write_reports_creates_files():
    samples = _make_samples(1)
    result = evaluate_dataset(samples)
    with tempfile.TemporaryDirectory() as tmpdir:
        paths = write_reports(result, Path(tmpdir))
        assert paths["json"].exists()
        assert paths["csv"].exists()
        assert paths["markdown"].exists()
