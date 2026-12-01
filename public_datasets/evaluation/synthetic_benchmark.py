"""Evaluation of the Doxis synthetic benchmark (kept apart from public datasets).

The benchmark directory holds ``ground_truth.json`` and ``documents/*.pdf`` and is only
ever read. For each document this module measures classification, field extraction
(with --use-llm), QR/stamp/signature presence and six controlled review signals.

``modules/verification`` does not implement consistency checks yet. Until it does, the
signals come from ``reference_verify``, a small rule baseline that returns the shared
``VerificationResult`` contract. Pass the real engine as ``verify_fn`` once it exists;
its checks are matched by ``rule_id`` (see SIGNALS).

A signal is a reason for manual review. It is neither a fraud label nor a verdict.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from io import StringIO
from pathlib import Path
from typing import Any, Callable

from modules.document_intelligence.ingestion import load_document
from modules.visual_detection import detect_qr, detect_signature_presence, detect_stamp_presence
from public_datasets.evaluation.extraction_metrics import precision_recall_f1
from public_datasets.evaluation.evaluation_runner import MetricGroup
from public_datasets.evaluation.ocr_metrics import reading_order_text
from public_datasets.evaluation.predictors import SampleSkipped, _extract, environment_versions
from public_datasets.evaluation.report_generator import _fmt, _none, confusion_table, md_table, stamp
from public_datasets.normalization.normalize_annotations import field_key, normalize_amount, normalize_date
from public_datasets.normalization.schema import NormalizedSample
from schemas.common import CheckStatus, DocumentType, FindingSeverity
from schemas.extraction import ExtractionResult
from schemas.verification import DetectionResult, VerificationCheck, VerificationResult

SIGNALS = ("missing_required_field", "qr_payload_mismatch", "date_inconsistency",
           "arithmetic_inconsistency", "missing_visual_element", "expired_identity_document")
ELEMENTS = ("qr", "stamp", "signature")
TEXT_SOURCES = ("pdf-text-layer", "ocr")

# Maps the wording of controlled anomalies to a signal.
_ANOMALY_PATTERNS = {
    "missing_required_field": r"\bblank\b|\bmissing\b",
    "qr_payload_mismatch": r"\bqr payload\b",
    "expired_identity_document": r"\bexpiry date\b.*\bbefore\b",
    "date_inconsistency": r"\bcommencement date\b.*\bcommencement date\b",
    "arithmetic_inconsistency": r"\bsum to\b",
}
_REQUIRED_LABELS = {
    "invoice": ("total_amount", "currency"),
    "certificate": ("certificate_number", "course"),
    "rental_agreement": ("monthly_rent", "property_address", "start_date", "end_date"),
    "application": ("application_id", "applicant", "email", "requested_service"),
    "academic_marksheet": ("marksheet_number", "student_id", "programme", "exam_date", "result"),
    "identity_document": ("document_id", "full_name", "date_of_birth", "issue_date", "expiry_date"),
}
_MARK_FIELDS_EXCLUDED = {"printed_total"}


class BenchmarkError(RuntimeError):
    """The benchmark is missing or invalid."""


@dataclass
class Case:
    case_id: str
    path: Path
    document_type: str
    fields: dict[str, Any]
    visual: dict[str, bool]
    signals: set[str]
    unmapped_anomalies: list[str]
    raw: dict[str, Any]


def load_benchmark(root: Path) -> tuple[list[Case], date, str]:
    """Return (cases, reference date, benchmark name). Verifies every SHA-256."""
    found = sorted(Path(root).rglob("ground_truth.json"))
    if not found:
        raise BenchmarkError(f"No ground_truth.json under {root}. Extract the synthetic benchmark there.")
    if len(found) > 1:
        raise BenchmarkError(f"Several benchmarks under {root}; pass one of {[str(p.parent) for p in found]}")
    base = found[0].parent
    try:
        data = json.loads(found[0].read_text(encoding="utf-8"))
        reference = date.fromisoformat(data["benchmark_reference_date"])
        raw_cases = data["cases"]
        cases = []
        for raw in raw_cases:
            path = (base / "documents" / raw["filename"]).resolve()
            if not path.is_relative_to(base.resolve()) or not path.is_file():
                raise BenchmarkError(f"[{raw['case_id']}] document not found: {raw['filename']}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != raw["source_sha256"]:
                raise BenchmarkError(f"[{raw['case_id']}] {raw['filename']} does not match its recorded SHA-256")
            kind = DocumentType(raw["document_type"]).value
            expected = raw["expected_verification"]
            signals, unmapped = set(), []
            for text in expected["controlled_anomalies"]:
                hit = next((s for s, p in _ANOMALY_PATTERNS.items() if re.search(p, text.lower())), None)
                signals.add(hit) if hit else unmapped.append(text)
            cases.append(Case(
                raw["case_id"], path, kind,
                {k: v["value"] for k, v in raw["expected_extraction"]["fields"].items() if v["present"]},
                {e: bool(expected[f"{e}_detected"]) for e in ELEMENTS}, signals, unmapped, raw))
    except BenchmarkError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise BenchmarkError(f"Invalid ground truth {found[0]}: {exc!r}") from exc
    required = required_elements(cases)
    for case in cases:
        if any(not case.visual[e] for e in required[case.document_type]):
            case.signals.add("missing_visual_element")
    return cases, reference, data.get("benchmark_name", base.name)


def required_elements(cases: list[Case]) -> dict[str, set[str]]:
    """An element is expected for a type when any document of that type carries it."""
    out: dict[str, set[str]] = {}
    for case in cases:
        out.setdefault(case.document_type, set()).update(e for e, seen in case.visual.items() if seen)
    return out


# --------------------------------------------------------------------------- text

def pdf_text_layer(content: bytes) -> str:
    try:
        import pymupdf
    except ImportError:  # PyMuPDF < 1.24.3
        import fitz as pymupdf
    with pymupdf.open(stream=content, filetype="pdf") as pdf:
        return "\n".join(page.get_text() for page in pdf)


def ocr_text(blocks: list[dict[str, Any]]) -> str:
    """Rebuild text lines from OCR blocks so that labels and values can be paired."""
    rows: list[list[dict[str, Any]]] = []
    for block in sorted((b for b in blocks if b.get("bbox")), key=lambda b: b["bbox"]["y1"] + b["bbox"]["y2"]):
        centre = (block["bbox"]["y1"] + block["bbox"]["y2"]) / 2
        if rows and rows[-1][0]["bbox"]["y1"] <= centre <= rows[-1][0]["bbox"]["y2"]:
            rows[-1].append(block)
        else:
            rows.append([block])
    return "\n".join(reading_order_text([(b["text"], *(b["bbox"][k] for k in ("x1", "y1", "x2", "y2")))
                                         for b in row]) for row in rows)


def parse_labels(text: str) -> list[tuple[str, str]]:
    """(label, value) pairs from "Label: value" lines or "Label:" followed by a value."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    pairs = []
    for i, line in enumerate(lines):
        label, sep, value = line.partition(":")
        if not sep or not field_key(label):
            continue
        value = value.strip()
        if not value and i + 1 < len(lines) and not lines[i + 1].endswith(":"):
            value = lines[i + 1]
        if field_key(value) == "blank":
            value = ""
        pairs.append((field_key(label), value))
    return pairs


# --------------------------------------------------------------------------- reference rules

@dataclass
class VerifyInput:
    extraction: ExtractionResult
    text: str
    document_type: str       # given, so a classifier error does not disable the rules
    detections: list[DetectionResult]
    required: set[str]
    reference_date: date


VerifyFn = Callable[[VerifyInput], VerificationResult]


def reference_verify(inp: VerifyInput) -> VerificationResult:
    """Transparent rule baseline for the six benchmark signals."""
    pairs = parse_labels(inp.text)
    labels: dict[str, str] = {}
    for key, value in pairs:
        labels.setdefault(key, value)
    checks: list[VerificationCheck] = []

    def check(rule: str, status: CheckStatus, text: str, **evidence: Any) -> None:
        checks.append(VerificationCheck(check_name=rule, rule_id=rule, status=status, description=text, evidence=evidence,
                                        severity=FindingSeverity.MEDIUM if status in _RAISED else FindingSeverity.INFO))

    def outcome(rule: str, problem: bool, text: str, status: CheckStatus = CheckStatus.MISMATCH, **evidence: Any) -> None:
        check(rule, status if problem else CheckStatus.PASS, text, **evidence)

    missing = [f for f in _REQUIRED_LABELS.get(inp.document_type, ()) if not labels.get(f)]
    outcome("missing_required_field", bool(missing), "Required fields without a value.", CheckStatus.MISSING, fields=missing)

    present = {d.element for d in inp.detections if d.detected}
    absent = sorted(inp.required - present)
    outcome("missing_visual_element", bool(absent), "Expected visual elements that were not detected.",
            CheckStatus.MISSING, elements=absent)

    qr = next((d for d in inp.detections if d.element == "qr" and d.detected), None)
    if qr is None:
        check("qr_payload_mismatch", CheckStatus.NOT_APPLICABLE, "No QR code detected.")
    else:
        try:
            payload = json.loads(qr.decoded_data or "")
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            check("qr_payload_mismatch", CheckStatus.UNREADABLE, "The QR payload could not be decoded.")
        else:
            page = field_key(inp.text)
            differing = {k: v for k, v in payload.items() if field_key(str(v)) not in page}
            outcome("qr_payload_mismatch", bool(differing), "QR values that are not printed on the page.", differing=differing)

    starts = {iso for k, v in pairs if k.endswith("start_date") and (iso := normalize_date(v))}
    end = normalize_date(labels.get("end_date"))
    if starts:
        bad = len(starts) > 1 or bool(end and max(starts) > end)
        outcome("date_inconsistency", bad, "Start dates must agree and not follow the end date.", starts=sorted(starts), end=end)
    else:
        check("date_inconsistency", CheckStatus.NOT_APPLICABLE, "No date range on this document.")

    def amounts(keys: list[str]) -> list[Decimal]:
        return [Decimal(a) for k in keys if (a := normalize_amount(labels[k]))]

    parts: list[Decimal] = []
    total: list[Decimal] = []
    if inp.document_type == "invoice" and "total_amount" in labels:
        parts = amounts([k for k in labels if k.startswith("item") or k == "tax"])
        total = amounts(["total_amount"])
    elif inp.document_type == "academic_marksheet" and "printed_total" in labels:
        parts = amounts([k for k, v in labels.items()
                         if re.fullmatch(r"\d{1,3}", v) and k not in _MARK_FIELDS_EXCLUDED])
        total = amounts(["printed_total"])
    if parts and total:
        outcome("arithmetic_inconsistency", sum(parts) != total[0], "Components must add up to the printed total.",
                components=[str(p) for p in parts], printed_total=str(total[0]))
    else:
        check("arithmetic_inconsistency", CheckStatus.NOT_APPLICABLE, "No components and total to compare.")

    expiry = normalize_date(labels.get("expiry_date")) if inp.document_type == "identity_document" else None
    if expiry:
        outcome("expired_identity_document", date.fromisoformat(expiry) < inp.reference_date,
                "Expiry date compared with the benchmark reference date.", expiry=expiry)
    else:
        check("expired_identity_document", CheckStatus.NOT_APPLICABLE, "No readable expiry date.")

    return VerificationResult(source_file_hash=inp.extraction.source_file_hash, detections=inp.detections, checks=checks)


_RAISED = {CheckStatus.MISMATCH, CheckStatus.MISSING}
_INCONCLUSIVE = {CheckStatus.UNREADABLE, CheckStatus.NEEDS_REVIEW}


# --------------------------------------------------------------------------- evaluation

def _detect(images: list[Any]) -> list[DetectionResult]:
    """Existing Doxis detectors, merged over pages."""
    qrs = [detect_qr(i) for i in images]
    # origin/main's newer detector renames some keys; only these are relied on.
    best = next((q for q in qrs if q.get("data")), next((q for q in qrs if q["detected"]), qrs[0]))
    return [
        DetectionResult(element="qr", detected=bool(best["detected"]), decoded_data=best.get("data") or None,
                        method="opencv_qr"),
        DetectionResult(element="stamp", detected=any(detect_stamp_presence(i)["detected"] for i in images),
                        method="visual_heuristic"),
        DetectionResult(element="signature", detected=any(detect_signature_presence(i)["detected"] for i in images),
                        method="visual_heuristic"),
    ]


def _counts() -> dict[str, int]:
    return {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "unsupported": 0}


def _tally(counts: dict[str, int], expected: bool, actual: bool) -> str:
    key = ("tp" if actual else "fn") if expected else ("fp" if actual else "tn")
    counts[key] += 1
    return key


def evaluate_benchmark(root: Path, *, text_source: str = "pdf-text-layer", use_llm: bool = False,
                       model: str | None = None, ocr: Any = None, verify_fn: VerifyFn | None = None) -> dict[str, Any]:
    """Evaluate every case and return a JSON-serialisable report payload."""
    if text_source not in TEXT_SOURCES:
        raise ValueError(f"text_source must be one of {TEXT_SOURCES}")
    if text_source == "ocr" and ocr is None:
        raise ValueError("text_source='ocr' needs an OCR engine")
    cases, reference, name = load_benchmark(root)
    required = required_elements(cases)
    metrics = MetricGroup("synthetic")
    signals = {s: _counts() for s in SIGNALS}
    visual = {e: _counts() for e in ELEMENTS}
    details: list[dict[str, Any]] = []
    skips: dict[str, int] = {}

    for case in cases:
        content = case.path.read_bytes()
        document = load_document(content, case.path.name)
        engine = "pdf_text_layer"
        try:
            if text_source == "ocr":
                results = [ocr.extract(page["image"]) for page in document.pages]
                if any(r.engine == "unavailable" for r in results):
                    raise SampleSkipped("ocr_engine_unavailable")
                text, engine = "\n".join(ocr_text(r.blocks) for r in results), results[0].engine
            else:
                text = pdf_text_layer(content)
            page = {"page_number": 1, "text": text, "ocr_engine": engine}
            prediction = _extract(page, case.path.name, document.source_file_hash, use_llm, model)
        except SampleSkipped as exc:
            skips[exc.reason] = skips.get(exc.reason, 0) + 1
            details.append({"case_id": case.case_id, "skipped": str(exc)})
            continue
        prediction["engine"] = engine
        sample = NormalizedSample(sample_id=case.case_id, dataset_name="synthetic", document_type=case.document_type,
                                  classification_label=case.document_type, normalized_fields=case.fields,
                                  ocr_ground_truth=pdf_text_layer(content))
        if text_source == "ocr":  # the text layer is the transcription; it has no boxes to score
            prediction["ocr_text"] = text
        metrics.add(sample, prediction, {})

        detections = _detect([p["image"] for p in document.pages])
        visual_outcome = {d.element: _tally(visual[d.element], case.visual[d.element], d.detected) for d in detections}

        extraction = ExtractionResult(filename=case.path.name, source_file_hash=document.source_file_hash,
                                      document_type=DocumentType(case.document_type),
                                      page_count=document.page_count, raw_text=text)
        result = (verify_fn or reference_verify)(VerifyInput(
            extraction, text, case.document_type, detections, required[case.document_type], reference))
        by_rule = {c.rule_id: c for c in result.checks}
        outcomes = {}
        for signal in SIGNALS:
            found, expected = by_rule.get(signal), signal in case.signals
            # A signal the engine does not implement or could not decide is not a failure.
            if found is None or found.status in _INCONCLUSIVE:
                signals[signal]["unsupported"] += 1
                outcomes[signal] = "unsupported"
            else:
                outcomes[signal] = _tally(signals[signal], expected, found.status in _RAISED)
        details.append({
            "case_id": case.case_id, "document_type": case.document_type,
            "predicted_type": prediction["classification_label"],
            "expected_signals": sorted(case.signals), "unmapped_anomalies": case.unmapped_anomalies,
            "signal_outcomes": outcomes, "visual_outcomes": visual_outcome,
            "checks": [c.model_dump(mode="json") for c in result.checks],
        })

    def scored(table: dict[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
        return {k: {**c, **precision_recall_f1(c["tp"], c["fp"], c["fn"])} for k, c in table.items()}

    return stamp({
        "dataset_name": "synthetic", "benchmark_name": name,
        "total_samples": len(cases), "evaluated_samples": metrics.samples,
        "skipped_samples": sum(skips.values()), "skip_reasons": skips,
        **{k: v for k, v in metrics.to_dict().items() if k not in ("evaluated_samples", "bbox_metrics")},
        "signals": scored(signals), "visual_elements": scored(visual), "cases": details,
        "config": {"text_source": text_source, "use_llm": use_llm, "reference_date": reference.isoformat(),
                   "verifier": "reference_rules" if verify_fn is None else getattr(verify_fn, "__name__", "custom")},
        "versions": environment_versions(use_llm, model),
        "elapsed_seconds": 0.0,
        "notes": ["Small regression fixture set; not statistically representative.",
                  "The reference rules were written against these fixtures; their scores are a regression check, "
                  "not evidence of accuracy on other documents.",
                  "Titles printed on the fixtures describe the anomaly. The reference rules do not read them, "
                  "but an LLM or classifier sees them."],
    })


# --------------------------------------------------------------------------- reports

_COLUMNS = ("tp", "fp", "fn", "tn", "unsupported", "precision", "recall", "f1")


def to_csv(report: dict[str, Any]) -> str:
    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["group", "name", *_COLUMNS])
    for group in ("signals", "visual_elements"):
        for name, row in report[group].items():
            writer.writerow([group, name, *(_fmt(row[c]) for c in _COLUMNS)])
    writer.writerow([])
    writer.writerow(["metric", "value"])
    writer.writerow(["generated_at", report["generated_at"]])
    writer.writerow(["evaluated_samples", report["evaluated_samples"]])
    writer.writerow(["classification_accuracy", _fmt(report["classification_metrics"]["accuracy"])])
    for k in ("mean_cer", "mean_wer"):
        writer.writerow([k, _fmt(report["ocr_metrics"][k])])
    writer.writerow(["extraction_micro_f1", _fmt(report["extraction_metrics"]["micro"]["f1"])])
    return buf.getvalue()


def to_markdown(report: dict[str, Any]) -> str:
    cls, ext, ocr = (report[k] for k in ("classification_metrics", "extraction_metrics", "ocr_metrics"))
    lines = [f"# {report['benchmark_name']} — Evaluation", "", f"**Generated:** {report['generated_at']}  ",
             f"**Content SHA-256:** `{report['content_sha256']}`", "",
             f"Evaluated {report['evaluated_samples']} of {report['total_samples']} documents "
             f"(skipped: {report['skip_reasons'] or 'none'}).", ""]
    if report["config"]["text_source"] != "ocr":
        lines += ["> Text came from the PDF text layer, so OCR was **not** exercised.", ""]
    if report["config"]["verifier"] == "reference_rules":
        lines += ["> Signals come from the evaluator's reference rules, because `modules/verification` has no "
                  "consistency checks yet. They do not measure a Doxis component.", ""]
    for title, key in (("Review signals", "signals"), ("Visual element presence", "visual_elements")):
        lines += [f"## {title}", "", *md_table([title, *(c.upper() if len(c) == 2 else c for c in _COLUMNS)],
                                              [[n, *(r[c] for c in _COLUMNS)] for n, r in report[key].items()])]
    lines += ["## Classification", "", f"Accuracy: {_fmt(cls['accuracy'])}", "", *confusion_table(cls["confusion_matrix"]),
              "## Extraction and OCR", "",
              f"- Field micro F1: {_fmt(ext['micro']['f1'])} ({ext['evaluated_samples']} documents scored)",
              f"- CER: {_fmt(ocr['mean_cer'])}, WER: {_fmt(ocr['mean_wer'])}", ""]
    if report["unsupported_metrics"]:
        lines += ["## Unsupported metrics", "", *md_table(["Metric", "Samples", "Reason"], [
            [m, n, r] for m, reasons in report["unsupported_metrics"].items() for r, n in reasons.items()])]
    lines += ["## Cases with differences", ""]
    rows = []
    for case in report["cases"]:
        if "skipped" in case:
            rows.append([case["case_id"], "skipped: " + case["skipped"]])
            continue
        diffs = [f"{k}: {v}" for k, v in {**case["signal_outcomes"], **case["visual_outcomes"]}.items()
                 if v in ("fp", "fn", "unsupported")]
        if case["unmapped_anomalies"]:
            diffs.append(f"anomaly without a signal category: {case['unmapped_anomalies']}")
        if diffs:
            rows.append([case["case_id"], ", ".join(diffs)])
    lines += md_table(["Case", "Differences from ground truth"], rows) if rows else ["None.", ""]
    for title, key in (("Configuration", "config"), ("Versions", "versions")):
        lines += [f"## {title}", "", *(f"- **{k}**: {_none(key, v)}" for k, v in report[key].items()), ""]
    lines += ["## Notes", "", *(f"- {n}" for n in report["notes"]), "", "---", f"> **Note:** {report['disclaimer']}", ""]
    return "\n".join(lines)
