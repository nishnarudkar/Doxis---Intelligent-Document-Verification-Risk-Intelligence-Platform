"""Synthetic benchmark evaluation, tested on PDFs generated at test time."""

from __future__ import annotations

import hashlib
import json
from datetime import date

import fitz
import pytest

from modules.document_intelligence.ocr import OCRResult
from public_datasets.evaluation import synthetic_benchmark as sb
from schemas.common import CheckStatus
from schemas.extraction import ExtractionResult
from schemas.verification import DetectionResult, VerificationCheck, VerificationResult
from scripts import evaluate_synthetic_benchmark

APP = "Application ID:\nA-1\nApplicant:\nAsha (Fictional)\nEmail:\n{email}\nRequested Service:\nDemo\n"


def build(root, cases):
    (root / "documents").mkdir(parents=True)
    entries = []
    for case_id, kind, text, anomalies in cases:
        pdf = fitz.open()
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


def statuses(kind, text, detections=(), required=(), reference=date(2026, 12, 1)):
    extraction = ExtractionResult(filename="x.pdf", source_file_hash="a" * 64, page_count=1)
    result = sb.reference_verify(sb.VerifyInput(extraction, text, kind, list(detections), set(required), reference))
    VerificationResult.model_validate(result.model_dump(mode="json"))  # shared contract
    assert {c.rule_id for c in result.checks} == set(sb.SIGNALS)
    return {c.rule_id: c.status for c in result.checks}


def qr(payload):
    return DetectionResult(element="qr", detected=True, decoded_data=payload, method="test")


@pytest.mark.parametrize("line,status", [("Email:\n[BLANK]", "missing"), ("Email:\nRequested Service:\nDemo", "missing"),
                                         ("Email: a@b.invalid", "pass")])
def test_missing_required_field(line, status):
    text = f"Application ID: A-1\nApplicant: Asha\n{line}\nRequested Service: Demo"
    assert statuses("application", text)["missing_required_field"].value == status


@pytest.mark.parametrize("payload,status", [
    ('{"name": "Mira Shah"}', CheckStatus.PASS), ('{"name": "Riya Shah"}', CheckStatus.MISMATCH),
    (None, CheckStatus.UNREADABLE), ("not json", CheckStatus.UNREADABLE), ("[1]", CheckStatus.UNREADABLE)])
def test_qr_payload(payload, status):
    assert statuses("certificate", "Name:\nMira  Shah", [qr(payload)])["qr_payload_mismatch"] == status


def test_no_qr_is_not_applicable():
    assert statuses("certificate", "x")["qr_payload_mismatch"] == CheckStatus.NOT_APPLICABLE


@pytest.mark.parametrize("text,status", [
    ("Start Date: 2026-12-01\nEnd Date: 2027-11-30", CheckStatus.PASS),
    ("Start Date: 2026-12-01\nClause 2 - Start Date: 2026-12-15", CheckStatus.MISMATCH),
    ("Start Date: 2028-12-01\nEnd Date: 2027-11-30", CheckStatus.MISMATCH),
    ("Nothing here", CheckStatus.NOT_APPLICABLE)])
def test_dates(text, status):
    assert statuses("rental_agreement", text)["date_inconsistency"] == status


@pytest.mark.parametrize("kind,text,status", [
    ("invoice", "Item A: INR 5,000.00\nTax: INR 900.00\nTotal Amount: INR 5,900.00", CheckStatus.PASS),
    ("invoice", "Item A: INR 5,000.00\nTax: INR 900.00\nTotal Amount: INR 6,900.00", CheckStatus.MISMATCH),
    ("academic_marksheet", "Maths: 78\nAI: 82\nPrinted Total: 160", CheckStatus.PASS),
    ("academic_marksheet", "Maths: 78\nAI: 82\nPrinted Total: 150", CheckStatus.MISMATCH),
    ("certificate", "Total Amount: 5", CheckStatus.NOT_APPLICABLE)])
def test_arithmetic(kind, text, status):
    assert statuses(kind, text)["arithmetic_inconsistency"] == status


@pytest.mark.parametrize("expiry,status", [("2024-01-01", CheckStatus.MISMATCH), ("2026-12-01", CheckStatus.PASS),
                                           ("2030-01-01", CheckStatus.PASS), ("soon", CheckStatus.NOT_APPLICABLE)])
def test_expiry(expiry, status):
    assert statuses("identity_document", f"Expiry Date: {expiry}")["expired_identity_document"] == status


def test_missing_visual_element():
    stamp = DetectionResult(element="stamp", detected=True, method="t")
    assert statuses("invoice", "", [stamp], ["stamp"])["missing_visual_element"] == CheckStatus.PASS
    assert statuses("invoice", "", [], ["stamp"])["missing_visual_element"] == CheckStatus.MISSING


def test_benchmark_runs_and_separates_signals(bench):
    before = {p: p.read_bytes() for p in bench.rglob("*") if p.is_file()}
    report = sb.evaluate_benchmark(bench)
    row = report["signals"]["missing_required_field"]
    assert (row["tp"], row["fp"], row["fn"], row["tn"]) == (1, 0, 0, 1)
    assert report["classification_metrics"]["accuracy"] == 1
    assert report["extraction_metrics"]["micro"]["f1"] is None  # no LLM: unsupported, not zero
    assert report["ocr_metrics"]["mean_cer"] is None            # text layer: OCR not exercised
    assert "field_extraction" in report["unsupported_metrics"]
    assert "fraud" not in json.dumps(report["signals"])
    assert before == {p: p.read_bytes() for p in bench.rglob("*") if p.is_file()}
    assert sb.evaluate_benchmark(bench)["content_sha256"] == report["content_sha256"]
    assert "not** exercised" in sb.to_markdown(report) and "signals,missing_required_field,1" in sb.to_csv(report)


def test_custom_verifier_and_unimplemented_signals(bench):
    def engine(inp):
        return VerificationResult(source_file_hash=inp.extraction.source_file_hash, checks=[VerificationCheck(
            check_name="x", rule_id="missing_required_field", status=CheckStatus.PASS, description="")])
    def undecided(inp):
        return VerificationResult(source_file_hash=inp.extraction.source_file_hash, checks=[VerificationCheck(
            check_name="x", rule_id=s, status=CheckStatus.UNREADABLE, description="") for s in sb.SIGNALS])
    rows = sb.evaluate_benchmark(bench, verify_fn=undecided)["signals"]
    assert all(r["unsupported"] == 2 and r["fn"] == r["tn"] == 0 for r in rows.values())
    report = sb.evaluate_benchmark(bench, verify_fn=engine)
    assert report["config"]["verifier"] == "engine"
    assert report["signals"]["missing_required_field"]["fn"] == 1
    assert report["signals"]["qr_payload_mismatch"]["unsupported"] == 2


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
