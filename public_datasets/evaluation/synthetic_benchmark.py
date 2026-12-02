"""Evaluation of the Doxis synthetic benchmark (kept apart from public datasets).

The benchmark directory holds ``ground_truth.json`` and ``documents/*.pdf`` and is only
ever read. Each document goes through ``analyze_document`` exactly as an upload would;
nothing from the ground truth reaches the pipeline except which visual elements a
document type is expected to carry, which a user would also declare. Findings are then
compared with the ground truth.

A signal is a reason for manual review. It is neither a fraud label nor a verdict.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date
from io import StringIO
from pathlib import Path
from typing import Any, Callable

import pymupdf

from modules.document_intelligence.ingestion import DocumentError
from modules.integration.analysis import Analysis, analyze_document
from modules.verification.detections import failed
from public_datasets.evaluation.evaluation_runner import MetricGroup
from public_datasets.evaluation.extraction_metrics import precision_recall_f1
from public_datasets.evaluation.predictors import environment_versions
from public_datasets.evaluation.report_generator import _fmt, _none, confusion_table, md_table, stamp
from public_datasets.normalization.schema import NormalizedSample
from schemas.common import CheckStatus, DocumentType
from schemas.verification import VerificationResult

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
# Verification rules that raise each signal.
SIGNAL_RULES = {
    "missing_required_field": ("required_field_missing",),
    "qr_payload_mismatch": ("qr_data_mismatch",),
    "date_inconsistency": ("cross_field_date_mismatch", "invalid_date"),
    "arithmetic_inconsistency": ("arithmetic_mismatch",),
    "missing_visual_element": ("required_qr_not_detected", "required_stamp_not_detected",
                               "required_signature_not_detected"),
    "expired_identity_document": ("document_expired",),
}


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


def pdf_text_layer(content: bytes) -> str:
    with pymupdf.open(stream=content, filetype="pdf") as pdf:
        return "\n".join(page.get_text() for page in pdf)


# --------------------------------------------------------------------------- evaluation

def counts() -> dict[str, int]:
    return {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "unsupported": 0}


def tally(row: dict[str, int], expected: bool, actual: bool) -> str:
    key = ("tp" if actual else "fn") if expected else ("fp" if actual else "tn")
    row[key] += 1
    return key


def raised(verification: VerificationResult, rules: tuple[str, ...], weak: bool = False) -> bool:
    """True if a check of these rules reports a finding. NEEDS_REVIEW counts only if ``weak``."""
    statuses = {CheckStatus.MISMATCH, CheckStatus.MISSING} | ({CheckStatus.NEEDS_REVIEW} if weak else set())
    return any(c.rule_id in rules and c.status in statuses for c in verification.checks)


def presence(row: dict[str, int], expected: bool, verification: VerificationResult, element: str) -> str:
    """Score one detector; a crashed detector is unsupported, not a miss."""
    found = [d for d in verification.detections if d.element == element]
    if not any(d.detected for d in found) and (not found or any(failed(d) for d in found)):
        row["unsupported"] += 1
        return "unsupported"
    return tally(row, expected, any(d.detected for d in found))


def _inconclusive(verification: VerificationResult, signal: str) -> bool:
    """The system said it could not check this, which is neither a hit nor a miss."""
    rules = {c.rule_id for c in verification.checks if c.status == CheckStatus.UNREADABLE}
    if signal == "missing_visual_element":
        return not raised(verification, SIGNAL_RULES[signal]) and any(
            r and r.startswith("required_") and r.endswith("_unreadable") for r in rules)
    return "document_text_unreadable" in rules or (signal == "qr_payload_mismatch" and "qr_unreadable" in rules)


def evaluate_benchmark(root: Path, *, text_source: str = "pdf-text-layer", use_llm: bool = False,
                       model: str | None = None, ocr: Any = None,
                       analyze: Callable[..., Analysis] = analyze_document) -> dict[str, Any]:
    """Evaluate every case and return a JSON-serialisable report payload."""
    if text_source not in TEXT_SOURCES:
        raise ValueError(f"text_source must be one of {TEXT_SOURCES}")
    if text_source == "ocr" and ocr is None:
        raise ValueError("text_source='ocr' needs an OCR engine")
    cases, reference, name = load_benchmark(root)
    required = required_elements(cases)
    metrics = MetricGroup("synthetic")
    signals = {s: counts() for s in SIGNALS}
    visual = {e: counts() for e in ELEMENTS}
    risk = {"contributions": 0, "explained": 0}
    details: list[dict[str, Any]] = []
    skips: dict[str, int] = {}

    for case in cases:
        content = case.path.read_bytes()
        try:
            report = analyze(content, case.path.name, expected_elements=required[case.document_type], today=reference,
                             ocr=ocr, use_llm=use_llm, model=model,
                             text_source="ocr" if text_source == "ocr" else "text_layer").report
        except DocumentError as exc:
            skips["document_error"] = skips.get("document_error", 0) + 1
            details.append({"case_id": case.case_id, "skipped": "document_error", "warnings": [str(exc)]})
            continue
        extraction, verification = report.extraction, report.verification
        reason = None
        if all(p.ocr_engine == "unavailable" for p in extraction.pages):
            reason = "no_text_layer" if text_source == "pdf-text-layer" else "ocr_engine_unavailable"
        elif use_llm and extraction.model_name is None:
            reason = "llm_failed"
        if reason:
            skips[reason] = skips.get(reason, 0) + 1
            details.append({"case_id": case.case_id, "skipped": reason, "warnings": extraction.warnings})
            continue

        prediction: dict[str, Any] = {
            "classification_label": extraction.document_type.value,
            "extracted_fields": {k: f.value for k, f in extraction.extracted_fields.items()},
        }
        if text_source == "ocr":  # the text layer is the transcription; it has no boxes to score
            prediction["ocr_text"] = " ".join(p.text for p in extraction.pages)
        metrics.add(NormalizedSample(
            sample_id=case.case_id, dataset_name="synthetic", document_type=case.document_type,
            classification_label=case.document_type, normalized_fields=case.fields,
            ocr_ground_truth=pdf_text_layer(content)), prediction, {})

        visual_outcome = {e: presence(visual[e], case.visual[e], verification, e) for e in ELEMENTS}
        outcomes = {}
        for signal in SIGNALS:
            if _inconclusive(verification, signal):
                signals[signal]["unsupported"] += 1
                outcomes[signal] = "unsupported"
            else:
                outcomes[signal] = tally(signals[signal], signal in case.signals,
                                         raised(verification, SIGNAL_RULES[signal]))
        # Explainable: every contribution has a reason and traces back to a reported finding.
        for part in verification.risk_assessment.contributions if verification.risk_assessment else []:
            risk["contributions"] += 1
            risk["explained"] += bool(part.reason) and any(
                c.rule_id == part.rule_id and c.status not in (CheckStatus.PASS, CheckStatus.NOT_APPLICABLE)
                for c in verification.checks)
        # A value the document does not contain must not appear in the output.
        absent = [k for k, v in case.raw["expected_extraction"]["fields"].items() if not v["present"]]
        details.append({
            "case_id": case.case_id, "document_type": case.document_type,
            "predicted_type": extraction.document_type.value,
            "expected_signals": sorted(case.signals), "unmapped_anomalies": case.unmapped_anomalies,
            "signal_outcomes": outcomes, "visual_outcomes": visual_outcome,
            "fabricated_fields": [f for f in absent if f in extraction.extracted_fields],
            "risk_score": verification.risk_assessment.score if verification.risk_assessment else None,
            "findings": [c.model_dump(mode="json") for c in verification.checks
                         if c.status not in (CheckStatus.PASS, CheckStatus.NOT_APPLICABLE)],
            "warnings": [*extraction.warnings, *verification.warnings],
        })

    def scored(table: dict[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
        return {k: {**c, **precision_recall_f1(c["tp"], c["fp"], c["fn"])} for k, c in table.items()}

    return stamp({
        "dataset_name": "synthetic", "benchmark_name": name,
        "total_samples": len(cases), "evaluated_samples": metrics.samples,
        "skipped_samples": sum(skips.values()), "skip_reasons": skips,
        **{k: v for k, v in metrics.to_dict().items() if k not in ("evaluated_samples", "bbox_metrics")},
        "signals": scored(signals), "visual_elements": scored(visual), "risk_explainability": risk, "cases": details,
        "config": {"text_source": text_source, "use_llm": use_llm, "reference_date": reference.isoformat()},
        "versions": environment_versions(use_llm, model),
        "elapsed_seconds": 0.0,
        "notes": ["Small regression fixture set; not statistically representative. The field labels in "
                  "config/document_fields.py cover these layouts, so scores say little about other documents.",
                  "Titles printed on the fixtures describe the anomaly. The rules do not read them, "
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
    for title, key in (("Review signals", "signals"), ("Visual element presence", "visual_elements")):
        lines += [f"## {title}", "", *md_table([title, *(c.upper() if len(c) == 2 else c for c in _COLUMNS)],
                                              [[n, *(r[c] for c in _COLUMNS)] for n, r in report[key].items()])]
    risk = report["risk_explainability"]
    lines += [f"Risk contributions with a reason and a matching finding: {risk['explained']} of "
              f"{risk['contributions']}.", ""]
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
        if case["fabricated_fields"]:
            diffs.append(f"fabricated: {case['fabricated_fields']}")
        if case["unmapped_anomalies"]:
            diffs.append(f"anomaly without a signal category: {case['unmapped_anomalies']}")
        if diffs:
            rows.append([case["case_id"], ", ".join(diffs)])
    lines += md_table(["Case", "Differences from ground truth"], rows) if rows else ["None.", ""]
    for title, key in (("Configuration", "config"), ("Versions", "versions")):
        lines += [f"## {title}", "", *(f"- **{k}**: {_none(key, v)}" for k, v in report[key].items()), ""]
    lines += ["## Notes", "", *(f"- {n}" for n in report["notes"]), "", "---", f"> **Note:** {report['disclaimer']}", ""]
    return "\n".join(lines)
