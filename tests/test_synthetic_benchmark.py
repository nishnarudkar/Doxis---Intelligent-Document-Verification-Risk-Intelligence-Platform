"""Synthetic benchmark evaluation, tested on PDFs generated at test time."""

from __future__ import annotations

import hashlib
import json

import pymupdf
import pytest

from modules.document_intelligence.ocr import OCRResult
from modules.document_intelligence.ingestion import DocumentError
from modules.integration.analysis import analyze_document
from public_datasets.evaluation import synthetic_benchmark as sb
from schemas.extraction import ExtractedField
from scripts import evaluate_synthetic_benchmark

APP = "Application ID:\nA-1\nApplicant:\nAsha (Fictional)\nEmail:\n{email}\nRequested Service:\nDemo\n"


def build(root, cases):
    (root / "documents").mkdir(parents=True)
    entries = []
    for case_id, kind, text, anomalies in cases:
        pdf = pymupdf.open()
        pdf.new_page().insert_text((50, 50), text, fontsize=11)
        content = pdf.tobytes()
        (root / "documents" / f"{case_id}.pdf").write_bytes(content)
        entries.append({
            "case_id": case_id, "filename": f"{case_id}.pdf", "document_type": kind,
            "source_sha256": hashlib.sha256(content).hexdigest(),
            "expected_extraction": {"fields": {"applicant_name": {"value": "Asha (Fictional)", "present": True},
                                               "email": {"value": None, "present": False}}, "required_fields": []},
            "expected_verification": {"qr_detected": False, "stamp_detected": False, "signature_detected": False,
                                      "controlled_anomalies": anomalies},
        })
    write(root, {"benchmark_name": "Test", "benchmark_reference_date": "2026-12-01", "cases": entries})


def write(root, data):
    (root / "ground_truth.json").write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def bench(tmp_path):
    root = tmp_path / "bench"
    build(root, [("APP-1", "application", APP.format(email="a@example.invalid"), []),
                 ("APP-2", "application", APP.format(email="[BLANK]"), ["Email field intentionally blank."])])
    return root


def test_benchmark_runs_and_separates_signals(bench):
    before = {p: p.read_bytes() for p in bench.rglob("*") if p.is_file()}
    report = sb.evaluate_benchmark(bench)
    row = report["signals"]["missing_required_field"]
    assert (row["tp"], row["fp"], row["fn"], row["tn"]) == (1, 0, 0, 1)
    assert report["classification_metrics"]["accuracy"] == 1
    assert report["extraction_metrics"]["micro"]["f1"] == 1
    assert report["cases"][1]["fabricated_fields"] == []
    risk = report["risk_explainability"]
    assert risk["contributions"] == risk["explained"] > 0
    assert report["ocr_metrics"]["mean_cer"] is None            # text layer: OCR not exercised
    assert "fraud" not in json.dumps(report["signals"])
    assert before == {p: p.read_bytes() for p in bench.rglob("*") if p.is_file()}
    assert sb.evaluate_benchmark(bench)["content_sha256"] == report["content_sha256"]
    assert "not** exercised" in sb.to_markdown(report) and "signals,missing_required_field,1" in sb.to_csv(report)


def test_pipeline_receives_no_ground_truth(bench):
    seen = []

    def spy(content, filename, **kw):
        seen.append((filename, kw))
        return analyze_document(content, filename, **kw)
    sb.evaluate_benchmark(bench, analyze=spy)
    assert len(seen) == 2
    for _, kw in seen:
        assert set(kw) == {"expected_elements", "today", "ocr", "use_llm", "model", "text_source"}


def test_unprocessable_document_is_skipped(bench):
    def broken(content, filename, **kw):
        raise DocumentError("no memory")
    report = sb.evaluate_benchmark(bench, analyze=broken)
    assert report["skip_reasons"] == {"document_error": 2} and "skipped" in sb.to_markdown(report)


def test_crashed_detector_is_unsupported(bench):
    def flaky(content, filename, **kw):
        result = analyze_document(content, filename, **kw)
        for d in result.report.verification.detections:
            d.detected, d.notes = False, ["Detector error: x"]
        return result
    rows = sb.evaluate_benchmark(bench, analyze=flaky)["visual_elements"]
    assert all(r["unsupported"] == 2 and r["fn"] == 0 for r in rows.values())


def test_system_errors_are_misses_not_hidden(bench):
    def blind(content, filename, **kw):
        result = analyze_document(content, filename, **kw)
        result.report.verification.checks = []
        return result
    row = sb.evaluate_benchmark(bench, analyze=blind)["signals"]["missing_required_field"]
    assert (row["tp"], row["fn"], row["tn"]) == (0, 1, 1)


def test_fabricated_value_is_reported(bench):
    def liar(content, filename, **kw):
        result = analyze_document(content, filename, **kw)
        result.report.extraction.extracted_fields["email"] = ExtractedField(value="x@y.invalid")
        return result
    report = sb.evaluate_benchmark(bench, analyze=liar)
    assert report["cases"][1]["fabricated_fields"] == ["email"] and "fabricated" in sb.to_markdown(report)


class LineOCR:
    """Returns the fixture's lines as Paddle-style line blocks."""

    def __init__(self, engine="paddleocr"):
        self.engine = engine

    def extract(self, image):
        lines = APP.format(email="a@example.invalid").splitlines()
        blocks = [{"text": t, "confidence": .9, "bbox": {"x1": 0., "y1": 20. * i, "x2": 90., "y2": 20. * i + 10}}
                  for i, t in enumerate(lines)]
        return OCRResult(" ".join(lines), blocks, self.engine, [])


def test_ocr_text_source(bench):
    report = sb.evaluate_benchmark(bench, text_source="ocr", ocr=LineOCR())
    assert report["ocr_metrics"]["evaluated_count"] == 2
    assert report["ocr_metrics"]["mean_cer"] < 0.2
    assert report["signals"]["missing_required_field"]["fn"] == 1  # the fake OCR always reads an email
    skipped = sb.evaluate_benchmark(bench, text_source="ocr", ocr=LineOCR("unavailable"))
    assert skipped["skip_reasons"] == {"ocr_engine_unavailable": 2} and skipped["evaluated_samples"] == 0
    assert "skipped" in sb.to_markdown(skipped)


@pytest.mark.parametrize("change", ["missing", "tampered", "gone", "invalid", "escape", "bad_type"])
def test_invalid_benchmarks_are_rejected(bench, change):
    gt = bench / "ground_truth.json"
    data = json.loads(gt.read_text(encoding="utf-8"))
    if change == "missing":
        gt.unlink()
    elif change == "tampered":
        (bench / "documents/APP-1.pdf").write_bytes(b"%PDF other")
    elif change == "gone":
        (bench / "documents/APP-1.pdf").unlink()
    elif change == "invalid":
        gt.write_text("{", encoding="utf-8")
    elif change == "escape":
        data["cases"][0]["filename"] = "../../x.pdf"
        write(bench, data)
    else:
        data["cases"][0]["document_type"] = "passport"
        write(bench, data)
    with pytest.raises(sb.BenchmarkError):
        sb.load_benchmark(bench)


def test_unknown_anomaly_wording_is_reported(bench):
    data = json.loads((bench / "ground_truth.json").read_text(encoding="utf-8"))
    data["cases"][0]["expected_verification"]["controlled_anomalies"] = ["Something new"]
    write(bench, data)
    cases, _, _ = sb.load_benchmark(bench)
    assert cases[0].unmapped_anomalies == ["Something new"] and not cases[0].signals


def test_cli(bench, tmp_path):
    out = tmp_path / "out"
    assert evaluate_synthetic_benchmark.main(["--root", str(bench), "--output-dir", str(out)]) == 0
    assert sorted(p.suffix for p in out.iterdir()) == [".csv", ".json", ".md"]
    assert evaluate_synthetic_benchmark.main(["--root", str(tmp_path / "none"), "--output-dir", str(out)]) == 1
