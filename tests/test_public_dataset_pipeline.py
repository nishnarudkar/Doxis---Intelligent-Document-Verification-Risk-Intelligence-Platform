"""Tests for real dataset layouts, download, predictors, runner, reports and scripts.

Everything runs on tiny fixtures: no network, OCR engine, LLM or dataset is needed.
"""

from __future__ import annotations

import io
import json
import urllib.error
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from modules.document_intelligence.ocr import OCRResult
from public_datasets import download as dl
from public_datasets.adapters.base_adapter import AdapterError, BaseAdapter, DatasetNotFoundError
from public_datasets.adapters.registry import ADAPTERS, create_adapter
from public_datasets.config import ConfigError, DatasetConfig, load_dataset_configs
from public_datasets.evaluation import predictors as pred
from public_datasets.evaluation.bbox_metrics import Box, detection_metrics
from public_datasets.evaluation.classification_metrics import ClassificationMetricsSummary
from public_datasets.evaluation.evaluation_runner import evaluate_dataset
from public_datasets.evaluation.extraction_metrics import ExtractionMetricsSummary
from public_datasets.evaluation.ocr_metrics import OCRMetricsSummary, character_error_rate, reading_order_text
from public_datasets.evaluation.report_generator import build_payload, to_csv, to_markdown, write_reports
from public_datasets.normalization.normalize_annotations import (
    canonical_value, field_key, map_dataset_label_to_document_type, normalize_amount, normalize_date,
    normalize_text_for_comparison,
)
from public_datasets.normalization.schema import NormalizedBoundingBox, NormalizedSample, TextBlock
from schemas.common import BoundingBox, DocumentType
from scripts import download_public_datasets, evaluate_public_datasets, prepare_public_datasets


def png(size=(60, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, "PNG")
    return buf.getvalue()


def put(path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode("utf-8"))


def sample(i=0, **kw) -> NormalizedSample:
    base = dict(sample_id=f"s{i}", dataset_name="d", document_type="invoice", ocr_ground_truth="Total 12.34",
                classification_label="receipt", normalized_fields={"total_amount": "12.34"},
                bounding_boxes=[NormalizedBoundingBox(x1=0, y1=0, x2=10, y2=10)])
    return NormalizedSample(**{**base, **kw})


def config(**kw) -> DatasetConfig:
    base = dict(name="funsd", enabled=False, description="", source_url="https://example.invalid", licence="L",
                licence_url="", access="free", download_method="url", local_dir="datasets/funsd",
                download_url="https://example.invalid/a.zip")
    return DatasetConfig(**{**base, **kw})


FUNSD_FORM = {"form": [
    {"id": 0, "text": "Date:", "box": [0, 0, 5, 5], "label": "question", "linking": [[0, 1]], "words": []},
    {"id": 1, "text": "1/2/99", "box": [6, 0, 9, 5], "label": "answer", "linking": [[0, 1]], "words": []},
]}


# ---------------------------------------------------------------- normalization

@pytest.mark.parametrize("raw,expected", [
    ("1,234.56", "1234.56"), ("1.234,56", "1234.56"), ("RM 9.00", "9.00"), ("60,000", "60000"),
    ("1,50,000", "150000"), ("1.234.567", "1234567"), ("9,5", "9.5"), ("-3.10", "-3.10"),
    ("n/a", None), ("", None), ("2 x 5.00", None),
])
def test_amount_formats(raw, expected):
    assert normalize_amount(raw) == expected


def test_lone_dot_group_is_thousands_only_when_declared():
    assert normalize_amount("60.000") == "60.000"
    assert normalize_amount("60.000", grouping_only=True) == "60000"


@pytest.mark.parametrize("raw", ["2024-13-45", "31/02/2023", "15 Foo 2020", "15 Marvel 2020", None])
def test_impossible_dates_are_rejected(raw):
    assert normalize_date(raw) is None


def test_date_order_is_a_stated_convention():
    assert normalize_date("03/04/2020") == "2020-04-03"
    assert normalize_date("03/04/2020", dayfirst=False) == "2020-03-04"
    assert normalize_date("25/12/18") == "2018-12-25"


def test_comparison_keeps_significant_separators():
    assert normalize_text_for_comparison("12.34") != normalize_text_for_comparison("1234")
    assert normalize_text_for_comparison("-5") != normalize_text_for_comparison("5")
    assert normalize_text_for_comparison("कि") != normalize_text_for_comparison("क")


def test_canonical_value_depends_on_field_kind():
    assert canonical_value("total_amount", "RM 9.00") == canonical_value("total_amount", "9")
    assert canonical_value("total", "100") == "100"
    assert canonical_value("invoice_date", "15/06/2023") == "2023-06-15"
    assert canonical_value("updated_by", "15/06/2023") != "2023-06-15"  # "date" must be a whole word
    assert field_key("Full Name:") == "full_name"


def test_numeric_rvl_ids_are_not_document_types():
    assert map_dataset_label_to_document_type("0") is None  # 0 is "letter", not invoice


# ---------------------------------------------------------------- adapters

def test_registry_matches_config_and_schema_values():
    configs = load_dataset_configs()
    assert {c.name for c in configs} == set(ADAPTERS)
    for cfg in configs:
        assert not cfg.enabled
        assert set(cfg.document_types) <= {t.value for t in DocumentType}


def test_unknown_adapter():
    with pytest.raises(AdapterError):
        create_adapter("nope", ".")


def test_funsd_links_ambiguity_and_missing_image(tmp_path):
    form = {"form": FUNSD_FORM["form"] + [
        {"id": 2, "text": "Name", "box": [0, 10, 5, 15], "label": "question", "linking": [[2, 3], [2, 4]]},
        {"id": 3, "text": "Doe", "box": [20, 10, 25, 15], "label": "answer", "linking": [[2, 3]]},
        {"id": 4, "text": "John", "box": [6, 10, 10, 15], "label": "answer", "linking": [[2, 4]]},
        {"id": 5, "text": "DATE", "box": [0, 20, 5, 25], "label": "question", "linking": []},
        {"id": 6, "text": "Fax", "box": [0, 30, 5, 35], "label": "question", "linking": [[6, 7]]},
        {"id": 8, "text": "Other", "box": [0, 40, 5, 45], "label": "question", "linking": [[0, 1]]},
        {"id": 7, "text": "", "box": [6, 30, 9, 35], "label": "answer", "linking": [[6, 7]]},
    ]}
    put(tmp_path / "dataset/training_data/annotations/a.json", form)
    (s,) = create_adapter("funsd", tmp_path).load_samples()
    assert s.normalized_fields == {"Name": "John Doe"}  # reading order; blank and duplicate excluded
    assert s.metadata["ambiguous_fields"] == ["date"]
    assert s.raw_annotations == form
    assert s.source_image_path is None


def test_sroie_reads_hugging_face_columns(tmp_path):
    raw = {"key": "X1", "image_size": {"width": 60, "height": 30}, "words": ["ACME SDN", "RM 9.00"],
           "bboxes": [[1, 2, 30, 9], [1, 12, 30, 19]],
           "entities": {"company": "ACME SDN", "date": "odd date", "address": "", "total": "RM 9.00"}}
    put(tmp_path / "test/X1.json", raw)
    put(tmp_path / "test/X1.jpg", png())
    (s,) = create_adapter("sroie", tmp_path).load_samples()
    assert s.normalized_fields == {"company": "ACME SDN", "date": "odd date", "total_amount": "9.00"}
    assert [b.x2 for b in s.bounding_boxes] == [30, 30]
    assert s.raw_annotations == raw
    assert s.source_image_path == "test/X1.jpg"


def cord_line(category, *words):
    return {"category": category, "words": [
        {"text": t, "is_key": k, "quad": {"x1": -2, "y1": 0, "x2": 9, "y2": 0, "x3": 9, "y3": 5, "x4": -2, "y4": 5}}
        for t, k in words]}


def test_cord_excludes_printed_key_and_multi_valued_fields(tmp_path):
    put(tmp_path / "dev/json/1.json", {"valid_line": [
        cord_line("total.total_price", ("TOTAL 1", 1), ("60.000", 0)), cord_line("menu.nm", ("Tea", 0)),
        cord_line("total.tax_price", ("1.000", 0)), cord_line("total.tax_price", ("2.000", 0))]})
    (s,) = create_adapter("cord", tmp_path, split="validation").load_samples()
    assert s.normalized_fields == {"total_amount": "60000"}
    assert s.bounding_boxes[0].x1 == 0  # clamped, not dropped
    with pytest.raises(DatasetNotFoundError):
        create_adapter("cord", tmp_path, split="test").load_samples()


def test_midv500_native_layout(tmp_path):
    put(tmp_path / "01_alb_id/ground_truth/01_alb_id.json",
        {"field01": {"value": "DOE", "quad": []}, "photo": {"quad": []}})
    put(tmp_path / "01_alb_id/ground_truth/CA/CA01_01.json", {"quad": [[0, 0], [9, 0], [9, 9], [0, 9]]})
    put(tmp_path / "01_alb_id/images/CA/CA01_01.tif", png())
    (s,) = create_adapter("midv500", tmp_path).load_samples()
    assert s.normalized_fields == {} and not s.has_field_ground_truth()
    assert s.metadata["ocr_value_targets"] == ["DOE"]
    assert len(s.metadata["document_quad"]) == 4
    assert not s.has_ocr_ground_truth()


def test_ephoie_is_not_a_marksheet(tmp_path):
    put(tmp_path / "labels/a.json", {"text_boxes": [
        {"text": "姓名", "box": [0, 0, 9, 0, 9, 5, 0, 5], "label": "7"}]})
    (s,) = create_adapter("ephoie", tmp_path).load_samples()
    assert s.document_type != DocumentType.ACADEMIC_MARKSHEET.value
    assert s.doxis_label() is None and s.normalized_fields == {}
    assert s.bounding_boxes[0].x2 == 9


def test_rvl_paths_resolve_and_unknown_class_is_skipped(tmp_path):
    put(tmp_path / "labels/test.txt", b"test/000000.tif 11\ntest/gone.tif 0\ntest/x.tif 99\n")
    put(tmp_path / "images/test/000000.tif", png())
    adapter = create_adapter("rvl_cdip", tmp_path)
    a, b = adapter.load_samples()
    assert (a.source_image_path, a.document_type) == ("images/test/000000.tif", "invoice")
    assert (b.source_image_path, b.document_type) == (None, "other")
    assert adapter.load_skips == {"unknown_class_id": 1}


def test_invalid_files_are_counted(tmp_path):
    folder = tmp_path / "dataset/testing_data/annotations"
    for name, content in (("a", b"{bad"), ("b", b"[]"), ("c", b'{"form": 3}'), ("d", b"\xff\xfe")):
        put(folder / f"{name}.json", content)
    adapter = create_adapter("funsd", tmp_path)
    assert adapter.load_samples() == []
    assert adapter.load_skips == {"unreadable_annotation": 2, "unexpected_annotation_structure": 2}


class Counting(BaseAdapter):
    DATASET_NAME = "d"

    def _iter_raw(self):
        for i in range(100):
            yield sample(i)


def test_seeded_subset_is_reproducible(tmp_path):
    def ids(seed):
        return [s.sample_id for s in Counting(tmp_path, max_samples=5, seed=seed).load_samples()]
    assert ids(1) == ids(1) != ids(2)
    assert len(set(ids(1))) == 5


@pytest.mark.parametrize("kw", [{"max_samples": 0}, {"max_samples": -1}, {"split": "dev"}])
def test_adapter_rejects_bad_arguments(tmp_path, kw):
    with pytest.raises(ValueError):
        Counting(tmp_path, **kw)


# ---------------------------------------------------------------- metrics

def test_reading_order_removes_list_order_effects():
    blocks = [("b", 10, 0, 18, 10), ("c", 0, 20, 8, 30), ("a", 0, 1, 8, 11)]
    assert reading_order_text(blocks) == reading_order_text(blocks[::-1]) == "a b c"


@pytest.mark.parametrize("a,b,dist", [("kitten", "sitting", 3), ("abc", "abcabc", 3), ("aa", "aaa", 1), ("ab", "ba", 2)])
def test_edit_distance(a, b, dist):
    assert character_error_rate(a, b) == pytest.approx(dist / len(a))


def test_ocr_case_handling_and_corpus_rate():
    assert character_error_rate("ABC", "abc") == 1 and character_error_rate("ABC", "abc", ignore_case=True) == 0
    summary = OCRMetricsSummary()
    summary.add("a", "b")
    summary.add("abcdefghi", "abcdefghi")
    data = summary.to_dict()
    assert (data["mean_cer"], data["corpus_cer"]) == (0.5, 0.1)


def test_extraction_prf_separates_missing_wrong_and_unlabelled():
    m = ExtractionMetricsSummary("d")
    m.add_sample({"a": "x", "b": "y", "c": "z", "e": None}, {"a": "x", "b": "no", "unlabelled": "?"})
    micro = m.to_dict()["micro"]
    assert (micro["missing_count"], micro["wrong_count"], micro["skipped_count"]) == (1, 1, 1)
    assert (micro["precision"], micro["recall"], micro["f1"]) == (0.5, 0.3333, 0.4)


def test_extraction_zero_is_a_value_and_aliases_apply():
    m = ExtractionMetricsSummary("d")
    m.add_sample({"total_amount": "0"}, {"Grand Total": 0}, {"total_amount": ["grand_total"]})
    assert m.to_dict()["micro"]["f1"] == 1


def test_extraction_unsupported_is_not_a_failure():
    m = ExtractionMetricsSummary("d")
    m.add_sample({"a": "x"}, None)
    assert m.to_dict()["micro"]["sample_count"] == 0 and m.to_dict()["micro"]["f1"] is None


def test_classification_counts_no_prediction_as_miss():
    m = ClassificationMetricsSummary()
    m.add("a", "a")
    m.add("a", None)
    m.add("b", "a")
    by = {x["label"]: x for x in m.per_class_metrics()}
    assert (by["a"]["tp"], by["a"]["fp"], by["a"]["fn"]) == (1, 1, 1)
    assert m.macro_averages()["recall"] == 0.25


def test_bbox_best_pair_wins():
    near, exact = Box(0, 0, 10, 8), Box(0, 0, 10, 10)
    result = detection_metrics([near, exact], [exact, Box(0, 0, 10, 4)], 0.5)
    assert result["tp"] == 2


def test_bbox_nothing_overlapping():
    assert detection_metrics([Box(0, 0, 1, 1)], [Box(5, 5, 6, 6)])["tp"] == 0


# ---------------------------------------------------------------- runner and predictors

def test_echo_is_perfect_for_every_available_metric():
    data = evaluate_dataset([sample(i) for i in range(3)], predict_fn=pred.echo_predict).to_dict()
    assert data["ocr_metrics"]["mean_cer"] == data["ocr_metrics"]["mean_wer"] == 0
    assert data["extraction_metrics"]["micro"]["f1"] == 1
    assert data["classification_metrics"]["accuracy"] == 1
    assert data["bbox_metrics"]["f1"] == 1
    assert data["unsupported_metrics"] == {}


def test_no_prediction_means_unsupported_not_error():
    data = evaluate_dataset([sample()]).to_dict()
    assert data["ocr_metrics"]["mean_cer"] is None
    assert data["classification_metrics"]["accuracy"] is None
    assert data["bbox_metrics"]["fn"] == 0
    assert set(data["unsupported_metrics"]) == {"ocr_cer", "ocr_wer", "field_extraction", "classification", "bbox"}


def test_empty_prediction_is_an_error_unlike_no_prediction():
    data = evaluate_dataset([sample()], predict_fn=lambda s: {
        "ocr_text": "", "extracted_fields": {}, "bounding_boxes": []}).to_dict()
    assert data["ocr_metrics"]["mean_cer"] == 1
    assert data["extraction_metrics"]["micro"]["missing_count"] == 1
    assert data["bbox_metrics"]["fn"] == 1


def test_missing_ground_truth_is_unsupported():
    bare = NormalizedSample(sample_id="x", dataset_name="d")
    data = evaluate_dataset([bare], predict_fn=lambda s: {
        "ocr_text": "t", "extracted_fields": {"a": 1}, "classification_label": "invoice",
        "bounding_boxes": [{"x1": 0, "y1": 0, "x2": 1, "y2": 1}]}).to_dict()
    assert data["bbox_metrics"]["fp"] == 0 and data["classification_metrics"]["accuracy"] is None
    assert len(data["unsupported_metrics"]) == 5


def test_receipt_label_is_compared_as_invoice_and_general_as_other():
    a = evaluate_dataset([sample()], predict_fn=lambda s: {"classification_label": "invoice"})
    b = evaluate_dataset([sample(document_type="other")], predict_fn=lambda s: {"classification_label": "general"})
    assert a.classification_metrics.accuracy == b.classification_metrics.accuracy == 1
    assert any("recall of that class" in w for w in a.warnings)


def test_per_document_type_and_no_mixing_of_datasets():
    result = evaluate_dataset([sample(0), sample(1, document_type="other")], predict_fn=pred.echo_predict)
    assert set(result.per_document_type) == {"invoice", "other"}
    with pytest.raises(ValueError, match="one dataset"):
        evaluate_dataset([sample(0), sample(1, dataset_name="e")])


def test_bbox_granularity_mismatch_is_unsupported():
    s = sample(metadata={"bbox_level": "word"})
    data = evaluate_dataset([s], predict_fn=lambda _: {"bounding_boxes": [], "bbox_level": "line"}).to_dict()
    assert data["bbox_metrics"]["fn"] == 0 and "bbox" in data["unsupported_metrics"]


def test_wer_is_unsupported_for_chinese():
    data = evaluate_dataset([sample(ocr_ground_truth="姓名张三", metadata={"language": "zh"})],
                            predict_fn=pred.echo_predict).to_dict()
    assert data["ocr_metrics"]["mean_cer"] == 0 and data["ocr_metrics"]["mean_wer"] is None
    assert "ocr_wer" in data["unsupported_metrics"]


def test_value_recall_matches_whole_values():
    s = sample(ocr_ground_truth=None, metadata={"ocr_value_targets": ["DOE", "ANN"]})
    data = evaluate_dataset([s], predict_fn=lambda _: {"ocr_text": "Doe JOHANNA"}).to_dict()
    assert data["ocr_metrics"]["value_recall"] == 0.5


def test_load_skips_and_predictor_errors_are_reported():
    def flaky(s):
        raise RuntimeError("boom")
    r = evaluate_dataset([sample()], predict_fn=flaky, load_skips={"unreadable_annotation": 2})
    assert (r.total_samples, r.evaluated_samples, r.skipped_samples) == (3, 0, 3)
    assert r.skip_reasons == {"predict_fn_error": 1, "unreadable_annotation": 2}


@pytest.mark.parametrize("bad", [0, -1, 1.5])
def test_runner_rejects_bad_threshold(bad):
    with pytest.raises(ValueError):
        evaluate_dataset([sample()], iou_threshold=bad)


def test_noisy_is_seeded_and_order_independent():
    samples = [sample(i, ocr_ground_truth="lorem ipsum dolor " * 5) for i in range(5)]
    noisy = pred.NoisyPredictor(seed=1)
    assert [noisy(s) for s in samples] == [noisy(s) for s in reversed(samples)][::-1]
    assert pred.NoisyPredictor(seed=2)(samples[0]) != noisy(samples[0])


def test_oracle_text_uses_real_classifier():
    out = pred.OracleTextPredictor()(sample(ocr_ground_truth="INVOICE subtotal amount due"))
    assert out["classification_label"] == "invoice" and "ocr_text" not in out
    free_form = sample(ocr_ground_truth="INVOICE", metadata={"open_vocabulary_fields": True})
    assert pred.OracleTextPredictor()(free_form)["extracted_fields"] is None


def llm(monkeypatch, response):
    def fake(prompt, model=None, **_):
        if isinstance(response, Exception):
            raise response
        return response
    monkeypatch.setattr("modules.document_intelligence.extraction.generate_json", fake)


def test_llm_fields_reach_the_metrics(monkeypatch):
    llm(monkeypatch, {"document_type": "invoice", "fields": {
        "total": {"value": "RM 12.34", "evidence": "12.34", "page_number": 1, "confidence": 0.9}}})
    r = evaluate_dataset([sample()], predict_fn=pred.OracleTextPredictor(use_llm=True),
                         field_aliases={"total_amount": ["total"]}, use_llm=True)
    assert r.to_dict()["extraction_metrics"]["micro"]["f1"] == 1


def test_llm_outage_skips_instead_of_scoring_zero(monkeypatch):
    from modules.document_intelligence.local_llm import LocalLLMError
    llm(monkeypatch, LocalLLMError("Cannot reach local Ollama at x"))
    r = evaluate_dataset([sample()], predict_fn=pred.OracleTextPredictor(use_llm=True))
    assert r.skip_reasons == {"llm_failed": 1} and r.evaluated_samples == 0


class FakeOCR:
    def __init__(self, engine="paddleocr"):
        self.engine, self.calls = engine, 0

    def extract(self, image):
        assert isinstance(image, np.ndarray) and image.ndim == 3
        self.calls += 1
        blocks = [{"text": "12.34", "confidence": .9, "bbox": {"x1": 30., "y1": 0., "x2": 50., "y2": 10.}},
                  {"text": "Total", "confidence": .9, "bbox": {"x1": 0., "y1": 0., "x2": 20., "y2": 10.}}]
        blocks = [] if self.engine == "unavailable" else blocks
        return OCRResult(" ".join(b["text"] for b in blocks), blocks, self.engine, [])


def test_doxis_predictor_end_to_end_with_fake_ocr(tmp_path):
    put(tmp_path / "a.png", png())
    boxes = [(0, 20, "Total"), (30, 50, "12.34")]
    blocks = [TextBlock(text=t, bbox=NormalizedBoundingBox(x1=a, y1=0, x2=b, y2=10)) for a, b, t in boxes]
    samples = [sample(i, source_image_path="a.png", text_blocks=blocks, bounding_boxes=[b.bbox for b in blocks],
                      metadata={"bbox_level": "line"}) for i in range(2)]
    ocr = FakeOCR()
    assert pred.DoxisPredictor(tmp_path, ocr=FakeOCR())(samples[0])["ocr_text"] == "12.34 Total"
    data = evaluate_dataset(samples, predict_fn=pred.DoxisPredictor(tmp_path, ocr=ocr)).to_dict()
    assert ocr.calls == 2  # one engine instance, reused
    assert data["ocr_metrics"]["mean_cer"] == 0  # no "[PAGE 1]" marker; block order neutralised
    assert data["ocr_metrics"]["reading_order_normalised_samples"] == 2
    assert data["bbox_metrics"]["f1"] == 1
    assert data["engines_used"] == {"paddleocr": 2}
    # Coordinates satisfy the shared Doxis contract as well.
    BoundingBox(**{k: getattr(blocks[0].bbox, k) for k in ("x1", "y1", "x2", "y2")})


@pytest.mark.parametrize("path,engine,reason", [
    (None, "paddleocr", "image_missing"), ("gone.png", "paddleocr", "image_missing"),
    ("../secret.png", "paddleocr", "image_missing"), ("bad.png", "paddleocr", "image_unreadable"),
    ("a.png", "unavailable", "ocr_engine_unavailable"),
])
def test_doxis_predictor_skip_reasons(tmp_path, path, engine, reason):
    root = tmp_path / "root"
    put(root / "a.png", png())
    put(root / "bad.png", b"not an image")
    put(tmp_path / "secret.png", png())
    r = evaluate_dataset([sample(source_image_path=path)],
                         predict_fn=pred.DoxisPredictor(root, ocr=FakeOCR(engine)))
    assert r.skip_reasons == {reason: 1}


def test_paddle_is_preferred_by_default(tmp_path):
    assert pred.DoxisPredictor(tmp_path).ocr.prefer_paddle is True


def test_missing_engines_fail_fast(monkeypatch):
    with pytest.raises(pred.PredictorUnavailable):
        pred.check_ocr(FakeOCR("unavailable"))

    def refuse(*a, **k):
        raise urllib.error.URLError("refused")
    monkeypatch.setattr(pred.urllib.request, "urlopen", refuse)
    with pytest.raises(pred.PredictorUnavailable, match="Ollama"):
        pred.make_predictor("oracle-text", use_llm=True)


def test_unknown_predictor():
    with pytest.raises(ValueError):
        pred.make_predictor("magic")


# ---------------------------------------------------------------- reports

def test_report_is_reproducible_and_complete():
    samples = [sample(i) for i in range(3)]
    a, b, c = (build_payload(evaluate_dataset(samples, predict_fn=pred.NoisyPredictor(s))) for s in (1, 1, 5))
    assert a["content_sha256"] == b["content_sha256"] != c["content_sha256"]
    for key in ("dataset_name", "evaluated_samples", "skip_reasons", "unsupported_metrics", "config", "versions",
                "generated_at", "provenance", "per_document_type"):
        assert key in a
    assert "paddleocr" in a["versions"] and "tesseract_binary" in a["versions"]


def test_markdown_and_csv_content():
    r = evaluate_dataset([sample(normalized_fields={"=cmd|x": "1"})], predict_fn=pred.echo_predict,
                         extra_config={"predictor": "echo"})
    md, text = to_markdown(r), to_csv(r)
    assert "MOCK RUN" in md and "Confusion matrix" in md and "not fraud probabilities" in md
    assert "=cmd\\|x" in md
    assert not any(line.startswith("=") for line in text.splitlines())
    assert "unsupported_" in to_csv(evaluate_dataset([sample()]))


def test_empty_dataset_report(tmp_path):
    r = evaluate_dataset([], dataset_name="funsd")
    paths = write_reports(r, tmp_path)
    assert json.loads(paths["json"].read_text(encoding="utf-8"))["evaluated_samples"] == 0
    assert "funsd" in paths["markdown"].name
    assert write_reports(r, tmp_path)["json"] != paths["json"]


# ---------------------------------------------------------------- configuration

@pytest.mark.parametrize("kw", [
    {"download_method": "ftp"}, {"download_method": "hf"}, {"download_url": "http://insecure.invalid"},
    {"default_max_samples": 0}, {"local_dir": "../outside"}, {"local_dir": "sample_documents/x"},
])
def test_invalid_config_is_rejected(kw):
    with pytest.raises(ConfigError):
        config(**kw)


@pytest.mark.parametrize("text", ["datasets: [", "datasets:\n  - {name: a}\n", "[]"])
def test_broken_registry_file(tmp_path, text):
    (tmp_path / "d.yaml").write_text(text)
    with pytest.raises(ConfigError):
        load_dataset_configs(tmp_path / "d.yaml")


def test_missing_registry_file(tmp_path):
    with pytest.raises(ConfigError):
        load_dataset_configs(tmp_path / "none.yaml")


def test_rvl_is_always_capped():
    cfg = next(c for c in load_dataset_configs() if c.name == "rvl_cdip")
    assert cfg.default_max_samples and cfg.default_max_samples <= 500


# ---------------------------------------------------------------- download

class Response(io.BytesIO):
    def __init__(self, data, status=200, length=None):
        super().__init__(data)
        self.status, self.headers = status, {"Content-Length": str(len(data) if length is None else length)}


def opener_for(*steps):
    seen, steps = [], list(steps)

    def opener(request, timeout):
        seen.append(request.get_header("Range"))
        step = steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step
    opener.seen = seen
    return opener


def http_error(code):
    return urllib.error.HTTPError("u", code, "x", {}, None)


def test_fetch_resumes_truncated_download(tmp_path):
    opener = opener_for(Response(b"abc", length=6), Response(b"def", status=206))
    dl.fetch("https://x.invalid", tmp_path / "f", opener=opener, sleep=lambda s: None)
    assert (tmp_path / "f").read_bytes() == b"abcdef"
    assert opener.seen == [None, "bytes=3-"]


def test_fetch_restarts_when_server_ignores_range(tmp_path):
    (tmp_path / "f.part").write_bytes(b"old")
    dl.fetch("https://x.invalid", tmp_path / "f", opener=opener_for(Response(b"new!")), sleep=lambda s: None)
    assert (tmp_path / "f").read_bytes() == b"new!"


@pytest.mark.parametrize("code,message", [(403, "Access denied"), (404, "Not available")])
def test_fetch_does_not_retry_permanent_errors(tmp_path, code, message):
    with pytest.raises(dl.DownloadError, match=message):
        dl.fetch("https://x.invalid", tmp_path / "f", opener=opener_for(http_error(code)), sleep=lambda s: None)


def test_fetch_gives_up_after_retries(tmp_path):
    with pytest.raises(dl.DownloadError, match="resume"):
        dl.fetch("https://x.invalid", tmp_path / "f", sleep=lambda s: None,
                 opener=opener_for(*[urllib.error.URLError("down")] * 4))


def make_zip(path, files):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)


@pytest.mark.parametrize("name", ["../evil.txt", "/abs.txt", "C:/x.txt", "a/../../x"])
def test_unsafe_archive_is_refused(tmp_path, name):
    make_zip(tmp_path / "a.zip", {name: "x"})
    with pytest.raises(dl.DownloadError, match="unsafe"):
        dl.extract_zip(tmp_path / "a.zip", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_corrupt_archive(tmp_path):
    put(tmp_path / "a.zip", b"nope")
    with pytest.raises(dl.DownloadError, match="ZIP"):
        dl.extract_zip(tmp_path / "a.zip", tmp_path / "out")


def test_url_download_records_provenance_and_is_not_repeated(tmp_path, monkeypatch):
    calls = []

    def fake_fetch(url, dest):
        calls.append(url)
        make_zip(dest, {"dataset/training_data/annotations/a.json": json.dumps(FUNSD_FORM), "__MACOSX/x": "junk"})
        return "abc"
    monkeypatch.setattr(dl, "fetch", fake_fetch)
    assert dl.download_dataset(config(), tmp_path, dry_run=True) == "dry_run"
    assert not (tmp_path / "datasets").exists() and not calls
    assert dl.download_dataset(config(), tmp_path) == "downloaded"
    assert dl.download_dataset(config(), tmp_path) == "already_present"
    assert len(calls) == 1
    entry = json.loads((tmp_path / "datasets" / dl.REGISTRY_FILE).read_text())["funsd"]
    assert entry["version"] == "sha256:abc" and entry["licence"] == "L" and entry["downloaded_at"]
    assert not (tmp_path / "datasets/funsd/__MACOSX").exists()


def hf_config(name):
    return config(name=name, download_method="hf", hf_repo=f"x/{name}", local_dir=f"datasets/{name}",
                  hf_splits=["test"])


RECORDS = {
    "sroie": lambda i: {"key": f"X{i}", "words": ["a"], "bboxes": [[0, 0, 5, 5]], "entities": {"company": "a"}},
    "cord": lambda i: {"ground_truth": json.dumps({"valid_line": [cord_line("menu.nm", (f"w{i}", 0))]})},
    "rvl_cdip": lambda i: {"label": 11},
}


def hooks(name, total=5, fail_at=None):
    started = []

    def stream(repo, split, revision, start):
        started.append((revision, start))
        for i in range(start, total):
            if i == fail_at:
                raise ConnectionError("lost")
            yield {"image": {"bytes": png(), "path": None}, **RECORDS[name](i)}
    return {"stream": stream, "revision": lambda repo: "sha1"}, started


@pytest.mark.parametrize("name", sorted(RECORDS))
def test_hf_download_is_readable_capped_resumable(tmp_path, name):
    cfg, root = hf_config(name), tmp_path / "datasets" / name
    broken, _ = hooks(name, fail_at=2)
    with pytest.raises(dl.DownloadError, match="resume"):
        dl.download_dataset(cfg, tmp_path, 4, **broken)
    good, started = hooks(name)
    good["revision"] = lambda repo: pytest.fail("revision must stay pinned")
    assert dl.download_dataset(cfg, tmp_path, 4, **good) == "downloaded"
    assert started == [("sha1", 2)]
    loaded = create_adapter(name, root).load_samples()
    assert len(loaded) == len({s.sample_id for s in loaded}) == 4
    assert all((root / s.source_image_path).is_file() for s in loaded)
    assert dl.download_dataset(cfg, tmp_path, 4, **good) == "already_present"
    assert dl.download_dataset(cfg, tmp_path, 50, **good) == "downloaded"  # extend to the end of the split
    assert len(create_adapter(name, root).load_samples()) == 5
    assert json.loads((root.parent / dl.REGISTRY_FILE).read_text())[name]["version"] == "sha1"


def test_rvl_resume_after_crash_between_label_and_state(tmp_path):
    cfg, root = hf_config("rvl_cdip"), tmp_path / "datasets/rvl_cdip"
    good, _ = hooks("rvl_cdip")
    dl.download_dataset(cfg, tmp_path, 2, **good)
    with (root / "labels/test.txt").open("a") as fh:
        fh.write("test/000002.png 11\n")  # written, but the state was not updated
    dl.download_dataset(cfg, tmp_path, 4, **good)
    assert len((root / "labels/test.txt").read_text().splitlines()) == 4


@pytest.mark.parametrize("error,hint", [
    (PermissionError("401 Unauthorized"), "credentials"), (RuntimeError("Dataset scripts are no longer supported"), "script"),
    (ImportError("datasets"), "pip install"), (FileNotFoundError("404"), "unavailable"),
])
def test_hf_errors_are_actionable(tmp_path, error, hint):
    def stream(*a):
        raise error
    with pytest.raises(dl.DownloadError, match=hint):
        dl.download_dataset(hf_config("sroie"), tmp_path, 1, stream=stream, revision=lambda r: "s")


@pytest.mark.parametrize("record", [{}, {"image": {"bytes": png()}}, {"image": {"bytes": b"??"}, **RECORDS["sroie"](0)},
                                    {"image": {"bytes": png()}, **RECORDS["sroie"](0), "key": "../evil"}])
def test_hf_unexpected_record_is_an_error(tmp_path, record):
    with pytest.raises(dl.DownloadError):
        dl.download_dataset(hf_config("sroie"), tmp_path, 1, stream=lambda *a: [record], revision=lambda r: "s")


def test_foreign_directory_is_not_touched(tmp_path):
    put(tmp_path / "datasets/sroie/cache.arrow", b"x")
    with pytest.raises(dl.DownloadError, match="did not write"):
        dl.download_dataset(hf_config("sroie"), tmp_path, 1, **hooks("sroie")[0])


def test_manual_dataset_is_never_fetched(tmp_path):
    cfg = next(c for c in load_dataset_configs() if c.name == "ephoie")
    with pytest.raises(dl.ManualDownloadRequired, match="Apply for access"):
        dl.download_dataset(cfg, tmp_path)


def test_corrupt_registry_is_reported_not_overwritten(tmp_path):
    put(tmp_path / dl.REGISTRY_FILE, b"{broken")
    with pytest.raises(dl.DownloadError):
        dl.record_provenance(tmp_path, config(), version="1")
    assert (tmp_path / dl.REGISTRY_FILE).read_bytes() == b"{broken"


# ---------------------------------------------------------------- command line

def test_download_cli_requires_explicit_selection(monkeypatch):
    monkeypatch.setattr(download_public_datasets, "download_dataset", lambda *a: pytest.fail("must not download"))
    for argv in ([], ["--datasets", "nope"], ["--datasets", "funsd", "--max-samples", "0"]):
        with pytest.raises(SystemExit) as exc:
            download_public_datasets.main(argv)
        assert exc.value.code == 2
    assert download_public_datasets.main(["--list"]) == 0


@pytest.mark.parametrize("error,code", [(dl.DownloadError("x"), 1), (dl.ManualDownloadRequired("x"), 3), (None, 0)])
def test_download_cli_exit_codes(monkeypatch, error, code):
    def fake(*a):
        if error:
            raise error
        return "downloaded"
    monkeypatch.setattr(download_public_datasets, "download_dataset", fake)
    assert download_public_datasets.main(["--datasets", "funsd"]) == code


def test_prepare_then_evaluate_cli(tmp_path, monkeypatch, capsys):
    put(tmp_path / "datasets/funsd/dataset/testing_data/annotations/a.json", FUNSD_FORM)
    put(tmp_path / "datasets/funsd/dataset/testing_data/annotations/b.json", b"{bad")
    monkeypatch.setattr(prepare_public_datasets, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(evaluate_public_datasets, "_PROJECT_ROOT", tmp_path)
    assert prepare_public_datasets.main(["--datasets", "funsd", "--output-dir", str(tmp_path / "idx")]) == 0
    index = json.loads((tmp_path / "idx/funsd.json").read_text(encoding="utf-8"))
    assert index["sample_count"] == 1 and index["load_skips"] == {"unreadable_annotation": 1}
    assert evaluate_public_datasets.main(
        ["--datasets", "funsd", "--predictor", "echo", "--output-dir", str(tmp_path / "out")]) == 0
    report = json.loads(next((tmp_path / "out/funsd").glob("*.json")).read_text(encoding="utf-8"))
    assert report["config"]["predictor"] == "echo" and report["skip_reasons"] == {"unreadable_annotation": 1}
    assert evaluate_public_datasets.main(["--datasets", "sroie", "--output-dir", str(tmp_path / "out")]) == 1
    assert "not_downloaded" in capsys.readouterr().out


def test_evaluate_cli_reports_unavailable_engine(tmp_path, monkeypatch, capsys):
    put(tmp_path / "datasets/funsd/dataset/testing_data/annotations/a.json", FUNSD_FORM)
    monkeypatch.setattr(evaluate_public_datasets, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("modules.document_intelligence.ocr.DocumentOCR",
                        lambda **kw: SimpleNamespace(extract=FakeOCR("unavailable").extract))
    assert evaluate_public_datasets.main(
        ["--datasets", "funsd", "--predictor", "doxis", "--output-dir", str(tmp_path / "out")]) == 1
    assert "predictor_unavailable" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("argv", [["--use-llm"], ["--predictor", "echo", "--use-doxis-pipeline"],
                                  ["--iou-threshold", "0"], ["--max-samples", "-1"], ["--datasets", "nope"]])
def test_evaluate_cli_usage_errors(argv):
    with pytest.raises(SystemExit) as exc:
        evaluate_public_datasets.main(argv)
    assert exc.value.code == 2
