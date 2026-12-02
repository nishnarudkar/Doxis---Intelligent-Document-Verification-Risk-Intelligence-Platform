"""Verification engine, risk, unified report and review marks."""

from __future__ import annotations

import hashlib
from datetime import date, datetime, timezone

import cv2
import pymupdf
import numpy as np
import pytest

from config.risk_rules import RISK_RULES, RISK_THRESHOLDS
from modules.document_intelligence.extraction import build_extraction_result
from modules.document_intelligence.ocr import OCRResult
from modules.integration import analysis, reviews
from modules.verification import consistency, detections, engine, forensics
from modules.verification.risk import FINDING_STATUSES, assess_risk
from schemas.common import CheckStatus as S
from schemas.report import AnalysisReport
from schemas.verification import DetectionResult, VerificationCheck, VerificationResult

TODAY = date(2026, 12, 1)
NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)
HEAD = {"invoice": "INVOICE", "certificate": "CERTIFICATE", "rental": "RENTAL AGREEMENT", "application": "APPLICATION FORM",
        "marks": "MARKSHEET", "id": "IDENTITY CARD"}


def extraction(kind, *lines, confidence=None):
    text = "\n".join([HEAD[kind], *lines]) if kind else "\n".join(lines)
    blocks = [{"text": t, "confidence": confidence, "bbox": {"x1": 0, "y1": 30 * i, "x2": 300, "y2": 30 * i + 20}}
              for i, t in enumerate(text.splitlines())] if confidence is not None else []
    return build_extraction_result(filename="x.png", source_file_hash="a" * 64, use_llm=False, page_results=[
        {"page_number": 1, "text": text, "text_blocks": blocks, "ocr_engine": "mock"}])


def one(checks, rule):
    return [c.status for c in checks if c.rule_id == rule]


def qr(data):
    return DetectionResult(element="qr", detected=True, decoded_data=data, method="t", page_number=1)


# ---------------------------------------------------------------- required fields

APP = ("Application ID: A-1", "Application Date: 2026-01-01", "Applicant: Asha", "Requested Service: Demo")


def test_blank_absent_and_complete_fields_are_distinguished():
    blank = consistency.check_required_fields(extraction("application", *APP, "Email: [BLANK]"))
    assert [(c.rule_id, c.status, c.evidence.get("field")) for c in blank] == [("required_field_missing", S.MISSING, "email")]
    (absent,) = consistency.check_required_fields(extraction("application", *APP))
    assert (absent.rule_id, absent.status, absent.evidence["fields"]) == ("required_field_not_located", S.NEEDS_REVIEW, ["email"])
    (full,) = consistency.check_required_fields(extraction("application", *APP, "Email: a@b.invalid"))
    assert full.status == S.PASS


# ---------------------------------------------------------------- dates

@pytest.mark.parametrize("kind,lines,status", [
    ("rental", ["Start Date: 2026-12-01", "End Date: 2027-11-30"], S.PASS),
    ("rental", ["Start Date: 2028-12-01", "End Date: 2027-11-30"], S.MISMATCH),
    ("rental", ["Start Date: 2026-12-01", "Clause 2 - Start Date: 2026-12-15"], S.MISMATCH),
    ("rental", ["Start Date: 2026-12-01", "Clause 2 - Start Date: 01/12/2026"], S.NOT_APPLICABLE),
    ("id", ["Issue Date: 2020-01-01", "Expiry Date: 2019-01-01"], S.MISMATCH),
    ("id", ["Date of Birth: 2021-01-01", "Issue Date: 2020-01-01"], S.MISMATCH),
    ("id", ["Issue Date: 2020-01-01", "Date: 2026-01-01", "Expiry Date: 2030-01-01"], S.PASS),
    ("certificate", ["Issue Date: 2020-01-01"], S.NOT_APPLICABLE)])
def test_dates(kind, lines, status):
    checks = consistency.check_dates(extraction(kind, *lines))
    assert one(checks, "cross_field_date_mismatch") == [status]


@pytest.mark.parametrize("value,found", [("2026-15-45", True), ("31/02/2026", True), ("2026-01-05", False),
                                         ("upon signature", False)])
def test_impossible_dates(value, found):
    checks = consistency.check_dates(extraction("invoice", f"Invoice Date: {value}"))
    assert bool(one(checks, "invalid_date")) is found


@pytest.mark.parametrize("value,status", [("2024-01-01", S.MISMATCH), ("2026-12-01", S.PASS), ("2030-01-01", S.PASS),
                                          ("soon", S.NOT_APPLICABLE)])
def test_expiry(value, status):
    assert one(consistency.check_expiry(extraction("id", f"Expiry Date: {value}"), TODAY), "document_expired") == [status]


# ---------------------------------------------------------------- arithmetic

@pytest.mark.parametrize("kind,lines,status", [
    ("invoice", ["Item A: INR 5,000.00", "Item B: INR 5,000.00", "Tax: INR 1,800.00", "Total Amount: INR 11,800.00"], [S.PASS]),
    ("invoice", ["Item A: INR 5,000.00", "Item B: INR 5,000.00", "Total Amount: INR 11,800.00"], [S.MISMATCH]),
    ("invoice", ["Subtotal: INR 100.00", "Tax: INR 18.00", "Discount: INR 8.00", "Total: INR 110.00"], [S.PASS]),
    ("invoice", ["Item A: 50.00", "Item B: 40.00", "Subtotal: 100.00", "Tax: 18.00", "Total: 118.00"], [S.MISMATCH, S.PASS]),
    ("invoice", ["Item A: 50.00", "Total: 118.00"], [S.NOT_APPLICABLE]),
    ("invoice", ["Total: 118.00"], [S.NOT_APPLICABLE]),
    ("marks", ["Maths: 78", "AI: 82", "Printed Total: 160"], [S.PASS]),
    ("marks", ["Maths: 78", "AI: 82", "Printed Total: 150"], [S.MISMATCH]),
    ("marks", ["Maths: 78", "Maths: 78", "Printed Total: 156"], [S.PASS]),
    ("certificate", ["Total: 5.00"], [S.NOT_APPLICABLE])])
def test_arithmetic(kind, lines, status):
    checks = consistency.check_arithmetic(extraction(kind, *lines))
    assert [c.status for c in checks] == status


def test_arithmetic_evidence_shows_the_numbers():
    (c,) = consistency.check_arithmetic(extraction("marks", "Maths: 78", "AI: 82", "Printed Total: 150"))
    assert (c.evidence["computed"], c.evidence["printed"]) == ("160", "150")


def test_uncertain_numbers_give_review_not_inconsistency():
    lines = ("Maths: 78", "AI: 82", "Printed Total: 150")
    assert one(consistency.check_arithmetic(extraction("marks", *lines, confidence=.3)), "arithmetic_mismatch") == [S.NEEDS_REVIEW]
    assert one(consistency.check_arithmetic(extraction("marks", *lines, confidence=.9)), "arithmetic_mismatch") == [S.MISMATCH]


# ---------------------------------------------------------------- codes

CERT = ("Certificate Number: C-1", "Issue Date: 2026-10-15", "Recipient: Mira Shah", "Signed by Dev Rao")


@pytest.mark.parametrize("data,status", [
    ('{"name": "Mira  SHAH", "date": "15/10/2026", "document_number": "C-1"}', S.PASS),
    ('{"name": "Riya Shah"}', S.MISMATCH), ('{"date": "2026-10-16"}', S.MISMATCH), ('{"document_number": "C-2"}', S.MISMATCH),
    ('{"name": "Dev Rao"}', S.NEEDS_REVIEW),   # printed, but as someone else
    ("name: Riya Shah\nref: C-1", S.MISMATCH), ('{"colour": "red"}', S.NEEDS_REVIEW),
    ("https://example.invalid/verify?id=1", S.NOT_APPLICABLE), ("[1]", S.NOT_APPLICABLE), ("{}", S.NOT_APPLICABLE),
    (None, S.UNREADABLE)])
def test_qr_payload(data, status):
    (c,) = consistency.check_qr_payload(extraction("certificate", *CERT), [qr(data)])
    assert c.status == status


def test_document_number_elsewhere_does_not_hide_a_mismatch():
    e = extraction("invoice", "Invoice ID: DIFFERENT-INV-1", "Test Reference: INV-1")
    (c,) = consistency.check_qr_payload(e, [qr('{"document_id": "INV-1"}')])
    assert c.status == S.MISMATCH and c.evidence["differences"][0]["document_values"]


def test_missing_codes_are_not_findings():
    assert consistency.check_qr_payload(extraction("certificate", *CERT), [])[0].status == S.NOT_APPLICABLE
    assert consistency.check_barcode(extraction("certificate", *CERT), []) == []


@pytest.mark.parametrize("data,status", [("C1", S.PASS), ("8901234567890", S.NEEDS_REVIEW)])
def test_barcode(data, status):
    d = DetectionResult(element="barcode", detected=True, decoded_data=data, method="t")
    assert consistency.check_barcode(extraction("certificate", *CERT), [d])[0].status == status


def test_expected_elements_only():
    assert consistency.check_expected_elements([], set()) == []
    absent = DetectionResult(element="stamp", detected=False, method="t")
    assert consistency.check_expected_elements([absent], {"stamp"})[0].status == S.MISSING
    assert consistency.check_expected_elements([qr(None)], {"qr"})[0].rule_id == "required_qr_unreadable"
    assert consistency.check_expected_elements([qr("x")], {"qr"})[0].status == S.PASS


@pytest.mark.parametrize("element", ["qr", "barcode", "stamp", "signature"])
def test_crashed_detector_is_not_reported_as_missing(monkeypatch, element):
    name = {"qr": "detect_qr", "barcode": "detect_barcode"}.get(element, f"detect_{element}_presence")
    monkeypatch.setattr(detections.visual_detection, name,
                        lambda image: {"detected": False, "method": "x", "error": "Insufficient memory"})
    r = engine.run_verification(original_pages=[{"image": np.full((60, 60, 3), 255, np.uint8)}], source_file_hash="a" * 64,
                                extraction=extraction("certificate", *CERT), expected_elements=[element])
    found = [c for c in r.checks if c.rule_id.startswith("required_" + element)]
    assert [(c.rule_id, c.status) for c in found] == [(f"required_{element}_unreadable", S.UNREADABLE)]
    assert found[0].rule_id in RISK_RULES and any("Insufficient memory" in w for w in r.warnings)


# ---------------------------------------------------------------- detection adapter

def qr_image():
    code = cv2.QRCodeEncoder_create().encode('{"name": "A"}')
    code = cv2.resize(code, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    image = np.full((600, 600), 255, dtype=np.uint8)
    image[100:100 + code.shape[0], 120:120 + code.shape[1]] = code
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def test_real_qr_round_trip():
    found = [d for d in detections.detect_page(qr_image(), 2) if d.element == "qr"]
    assert found[0].decoded_data == '{"name": "A"}' and found[0].page_number == 2
    assert abs(found[0].bbox.x1 - 120) < 45 and "does not establish" in found[0].notes[0]


def test_blank_page_has_no_codes():
    blank = np.full((400, 300, 3), 255, dtype=np.uint8)
    assert {d.element: d.detected for d in detections.detect_page(blank, 1)} == dict.fromkeys(
        ("qr", "barcode", "stamp", "signature"), False)


def test_detector_errors_surface():
    result = engine.run_verification(original_pages=[{"image": None}], extraction=extraction("certificate", *CERT),
                                     source_file_hash="a" * 64)
    assert any("Detector error" in w for w in result.warnings)


def test_boxes_are_clamped_to_the_contract():
    assert detections._box({"x": -5, "y": -2, "width": 10, "height": 4}).model_dump() == {"x1": 0, "y1": 0, "x2": 5, "y2": 2}


# ---------------------------------------------------------------- metadata

def pdf(**metadata):
    doc = pymupdf.open()
    doc.new_page()
    doc.set_metadata(metadata)
    return doc.tobytes()


@pytest.mark.parametrize("meta,count", [
    ({"creationDate": "D:20260101120000Z", "modDate": "D:20260201120000+05'30'"}, 0),
    ({"creationDate": "D:20260201000000Z", "modDate": "D:20260101000000Z"}, 1),
    ({"creationDate": "D:20351231235959"}, 1), ({"creationDate": "D:20261345"}, 1), ({"creationDate": "yesterday"}, 1),
    ({"creationDate": "D:20261201180000Z"}, 0), ({"producer": "Any Tool"}, 0), ({}, 0)])
def test_metadata_indicators(meta, count):
    assert len(forensics.analyse_file(pdf(**meta), NOW).indicators) == count


def test_metadata_is_a_weak_indicator():
    f = forensics.analyse_file(pdf(creationDate="D:20351231235959"), NOW)
    (c,) = consistency.check_metadata(f)
    assert c.status == S.NEEDS_REVIEW and "not proof" in c.description


def test_images_and_broken_pdfs():
    assert not forensics.analyse_file(b"\x89PNG", NOW).metadata_available
    assert "could not be read" in forensics.analyse_file(b"%PDF-1.7 broken", NOW).indicators[0]


@pytest.mark.parametrize("raw,iso", [("D:2026", "2026-01-01T00:00:00+00:00"), ("D:20260102030405-08'00'", "2026-01-02T03:04:05-08:00"),
                                     ("", None), (None, None), ("D:20260230", None)])
def test_pdf_dates(raw, iso):
    parsed = forensics.parse_pdf_date(raw)
    assert (parsed.isoformat() if parsed else None) == iso


# ---------------------------------------------------------------- risk

def finding(rule, status=S.MISMATCH):
    return VerificationCheck(check_name=rule, rule_id=rule, status=status, description="because")


def test_inconsistency_rules_reach_the_moderate_band():
    floor = RISK_THRESHOLDS["moderate"][0]
    high = {rule: spec["points"] for rule, spec in RISK_RULES.items() if spec["severity"] == "high"}
    assert high and all(points >= floor for points in high.values()), high


INCONSISTENT_DOCUMENTS = {
    "cross_field_date_mismatch": lambda: consistency.check_dates(
        extraction("rental", "Start Date: 2028-12-01", "End Date: 2027-11-30")),
    "invalid_date": lambda: consistency.check_dates(extraction("invoice", "Invoice Date: 2026-15-45")),
    "document_expired": lambda: consistency.check_expiry(extraction("id", "Expiry Date: 2024-01-01"), TODAY),
    "arithmetic_mismatch": lambda: consistency.check_arithmetic(
        extraction("marks", "Maths: 78", "AI: 82", "Printed Total: 150")),
    "qr_data_mismatch": lambda: consistency.check_qr_payload(
        extraction("certificate", *CERT), [qr('{"name": "Riya Shah"}')]),
}


@pytest.mark.parametrize("rule", sorted(INCONSISTENT_DOCUMENTS))
def test_one_inconsistency_is_never_shown_as_low(rule):
    """The band and the recommendation must agree: an inconsistency recommends review."""
    checks = INCONSISTENT_DOCUMENTS[rule]()
    assert [c.rule_id for c in checks if c.status == S.MISMATCH] == [rule]
    risk = assess_risk(checks)
    assert risk.category != "low", (rule, risk.score)
    assert analysis.recommend(VerificationResult(source_file_hash="a" * 64, checks=checks)).startswith(
        "Review recommended")


def test_all_inconsistency_rules_are_covered():
    """A new rule that can report an inconsistency must be added above."""
    import inspect
    import re
    source = inspect.getsource(consistency)
    emitting = set(re.findall(r'_check\(\s*"([a-z_]+)"[^)]*?MISMATCH', source, re.S))
    emitting |= {"cross_field_date_mismatch", "arithmetic_mismatch", "qr_data_mismatch"}  # passed via a variable
    assert emitting == set(INCONSISTENT_DOCUMENTS)


def test_every_emitted_rule_has_a_weight():
    import inspect
    import re
    rules = set(re.findall(r'_check\(\s*"([a-z_]+)"', inspect.getsource(consistency)))
    rules |= {"cross_field_date_mismatch", "arithmetic_mismatch"}
    rules |= {f"required_{e}_not_detected" for e in engine.ELEMENTS} | {"required_qr_unreadable", "required_barcode_unreadable"}
    assert rules <= set(RISK_RULES)


@pytest.mark.parametrize("status", list(S))
def test_only_findings_contribute(status):
    assert bool(assess_risk([finding("qr_data_mismatch", status)]).contributions) == (status in FINDING_STATUSES)


def test_no_findings_never_claims_authenticity():
    r = assess_risk([])
    assert (r.score, r.category) == (0, "low") and "does not establish" in r.explanation and r.is_fraud_probability is False


def test_repeats_do_not_inflate_and_score_is_capped():
    assert assess_risk([finding("qr_data_mismatch")] * 9).score == RISK_RULES["qr_data_mismatch"]["points"]
    r = assess_risk([finding(rule) for rule in RISK_RULES])
    assert r.score == 100 and r.category == "critical" and "Capped" in r.explanation


@pytest.mark.parametrize("points,category", [(0, "low"), (24, "low"), (25, "moderate"), (49, "moderate"), (50, "high"),
                                             (74, "high"), (75, "critical"), (100, "critical")])
def test_category_boundaries(monkeypatch, points, category):
    monkeypatch.setitem(RISK_RULES, "x", {"points": points, "severity": "low"})
    assert assess_risk([finding("x")]).category == category


def test_contributions_are_explained_and_sorted():
    r = assess_risk([finding("field_needs_review", S.NEEDS_REVIEW), finding("qr_data_mismatch")])
    assert [c.rule_id for c in r.contributions] == ["qr_data_mismatch", "field_needs_review"]
    assert all(c.reason and c.related_check for c in r.contributions)
    assert sum(c.points for c in r.contributions) == r.score


def test_unknown_rule_is_ignored():
    assert assess_risk([finding("from_the_future")]).score == 0


# ---------------------------------------------------------------- engine and report

def verify(e, **kw):
    return engine.run_verification(original_pages=[], extraction=e, source_file_hash="a" * 64, today=TODAY, **kw)


def test_unreadable_text_is_one_finding_not_many():
    r = verify(extraction("", ""))
    assert [c.rule_id for c in r.checks if c.status in FINDING_STATUSES] == ["document_text_unreadable"]


def test_unknown_type_and_low_confidence():
    r = verify(extraction("", "hello there", confidence=.4))
    assert {c.rule_id for c in r.checks if c.status in FINDING_STATUSES} == {"document_type_unknown", "ocr_confidence_low"}


def test_crashing_check_is_contained(monkeypatch):
    def boom(*a):
        raise RuntimeError("boom")
    monkeypatch.setattr(consistency, "check_arithmetic", boom)
    r = verify(extraction("id", "Expiry Date: 2024-01-01"))
    assert any("Arithmetic checks could not be completed" in w for w in r.warnings)
    assert one(r.checks, "document_expired") == [S.MISMATCH]
    assert "could not be completed" in analysis.recommend(r)


def test_hashes_must_agree():
    e = extraction("certificate", *CERT)
    with pytest.raises(ValueError, match="different file"):
        engine.run_verification(original_pages=[], extraction=e, source_file_hash="b" * 64)
    with pytest.raises(ValueError, match="does not match"):
        verify(e, original_bytes=b"other")
    with pytest.raises(ValueError, match="Unknown visual"):
        verify(e, expected_elements=["hologram"])
    with pytest.raises(ValueError, match="different files"):
        analysis.build_report(e, VerificationResult(source_file_hash="b" * 64))


def test_findings_carry_evidence():
    r = verify(extraction("rental", "Start Date: 2028-12-01", "End Date: 2027-11-30", "Email: x"))
    assert all(c.evidence for c in r.checks if c.status == S.MISMATCH)


@pytest.mark.parametrize("checks,text", [
    ([], "no findings"), ([finding("x")], "inconsistency"), ([finding("x", S.NEEDS_REVIEW)], "warning"),
    ([finding("document_text_unreadable", S.UNREADABLE)], "could not be read")])
def test_recommendation_never_decides(checks, text):
    words = analysis.recommend(VerificationResult(source_file_hash="a" * 64, checks=checks))
    assert text in words and "not a decision about authenticity" in words
    assert "fraud" not in words and "genuine" not in words


def check(rule, status, severity, page=None, name=None, description="because"):
    return VerificationCheck(check_name=name or rule, rule_id=rule, status=status, severity=severity,
                             description=description, page_number=page)


def test_review_actions_follow_findings_in_order():
    from schemas.common import FindingSeverity as F
    checks = [check("field_needs_review", S.NEEDS_REVIEW, F.LOW, name="Uncertain fields"),
              check("ocr_confidence_low", S.PASS, F.INFO),
              check("required_field_missing", S.MISSING, F.MEDIUM, page=1, name="Required field: email"),
              check("qr_data_mismatch", S.MISMATCH, F.HIGH, page=2, name="QR content"),
              check("qr_data_mismatch", S.MISMATCH, F.HIGH, page=2, name="QR content")]  # same finding twice
    assert analysis.review_actions(VerificationResult(source_file_hash="a" * 64, checks=checks)) == [
        "Investigate: QR content (page 2) - compare the decoded QR data with the printed values and confirm with the issuer",
        "Review: Required field: email (page 1) - obtain the missing information from the submitter",
        "Review: Uncertain fields - compare the uncertain values with the page image"]


def test_review_actions_for_unknown_rules_and_incomplete_checks():
    from schemas.common import FindingSeverity as F
    v = VerificationResult(source_file_hash="a" * 64, warnings=["Arithmetic checks could not be completed"], checks=[
        check("required_stamp_not_detected", S.MISSING, F.MEDIUM, name="Expected stamp"),
        check("from_the_future", S.NEEDS_REVIEW, F.LOW, name="New check", description="A new rule fired.")])
    assert analysis.review_actions(v) == [
        "Review: Expected stamp - check the page image for the expected element",
        "Review: New check - A new rule fired.",
        "Review: checks that could not be completed - see the processing messages."]


def test_no_findings_means_no_actions():
    assert analysis.review_actions(VerificationResult(source_file_hash="a" * 64)) == []


def test_review_actions_never_decide():
    from schemas.common import FindingSeverity as F
    text = " ".join(analysis.review_actions(VerificationResult(source_file_hash="a" * 64, checks=[
        check(rule, S.MISMATCH, F.HIGH) for rule in analysis._RULE_ACTIONS]))).lower()
    for word in ("fraud", "fake", "forged", "genuine", "authentic"):
        assert word not in text


def test_report_schema_version_and_old_reports():
    e = extraction("certificate", *CERT)
    report = analysis.build_report(e, VerificationResult(source_file_hash="a" * 64))
    assert report.schema_version == "1.1" and report.review_actions == []
    old = report.model_dump(mode="json")
    old.pop("review_actions")
    old["schema_version"] = "1.0"
    assert AnalysisReport.model_validate(old).review_actions == []  # reports saved before 1.1 still load


class FakeOCR:
    def extract(self, image):
        lines = ["IDENTITY CARD", "Document ID: D-1", "Full Name: Asha", "Date of Birth: 2000-01-01",
                 "Issue Date: 2014-01-01", "Expiry Date: 2024-01-01"]
        blocks = [{"text": t, "confidence": .9, "bbox": {"x1": 0, "y1": 30 * i, "x2": 200, "y2": 30 * i + 20}}
                  for i, t in enumerate(lines)]
        return OCRResult("\n".join(lines), blocks, "paddleocr", [])


def test_end_to_end_report_round_trips():
    content = cv2.imencode(".png", qr_image())[1].tobytes()
    result = analysis.analyze_document(content, "id.png", ocr=FakeOCR(), use_llm=False, today=TODAY)
    report = AnalysisReport.model_validate_json(result.report.model_dump_json())
    assert report.source_file_hash == hashlib.sha256(content).hexdigest() == report.verification.forensics.sha256
    assert report.extraction.extracted_fields["full_name"].evidence[0].bbox
    assert {c.rule_id for c in report.verification.risk_assessment.contributions} == {"document_expired", "qr_data_mismatch"}
    assert report.review_recommendation.startswith("Review recommended") and report.generated_at
    assert len(result.document.pages) == 1


def test_llm_failure_still_gives_a_report(monkeypatch):
    from modules.document_intelligence import extraction as ex
    from modules.document_intelligence.local_llm import LocalLLMError

    def down(*a, **k):
        raise LocalLLMError("Cannot reach local Ollama")
    monkeypatch.setattr(ex, "generate_json", down)
    content = cv2.imencode(".png", qr_image())[1].tobytes()
    report = analysis.analyze_document(content, "id.png", ocr=FakeOCR(), today=TODAY).report
    assert "Cannot reach" in report.extraction.warnings[0] and report.extraction.extracted_fields


def test_invalid_file_raises_a_readable_error():
    with pytest.raises(ValueError, match="not a valid PDF"):
        analysis.analyze_document(b"nope", "x.pdf")


# ---------------------------------------------------------------- review marks

def test_review_marks_keep_history(tmp_path):
    h = "a" * 64
    assert reviews.load_marks(h, tmp_path) == []
    reviews.save_mark(h, "x.pdf", "needs_review", "look at the total", tmp_path)
    reviews.save_mark(h, "x.pdf", "review_completed", root=tmp_path)
    assert [m.status for m in reviews.load_marks(h, tmp_path)] == ["needs_review", "review_completed"]


@pytest.mark.parametrize("file_hash,status", [("../../x", "needs_review"), ("a" * 64, "authentic"), ("a" * 64, "fraud")])
def test_review_marks_reject_bad_input(tmp_path, file_hash, status):
    with pytest.raises(ValueError):
        reviews.save_mark(file_hash, "x", status, root=tmp_path)


def test_review_marks_cannot_read_outside_their_folder(tmp_path):
    (tmp_path / "x.json").write_text("[]")
    with pytest.raises(ValueError):
        reviews.load_marks("../x", tmp_path / "reviews")
