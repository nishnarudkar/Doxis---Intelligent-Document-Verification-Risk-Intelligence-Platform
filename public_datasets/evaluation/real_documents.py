"""Evaluation on the user's own real documents (scans and photos), labelled by hand.

The documents and ``labels.json`` live in ``real_documents/``, which git ignores. ``draft``
runs Doxis on documents that have no label yet and pre-fills an entry for each one; a
person then corrects every value against the paper document and sets ``"reviewed": true``.
Only reviewed entries are scored, so a pre-filled value that nobody checked never counts.

Scored per reviewed document:
- document type;
- each labelled field: correct, wrong or missed (values compared as dates, amounts or text
  without case and punctuation); fields listed in ``absent_fields`` that Doxis still filled
  count as spurious;
- QR code, barcode, stamp and signature presence (``null`` = not sure, not scored);
- ``has_problem``: whether the document really contains an inconsistency (contradicting dates,
  a wrong total, an expired document, a QR code that disagrees). Doxis "flags" a document when
  it reports at least one inconsistency. Warnings on documents without a problem are counted
  separately as review burden.

The Markdown summary names files and fields but never prints a document's values, so it can be
shared; the JSON details contain the values and stay local.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean, median
from typing import Any, Callable

from config.document_fields import fields_for
from config.settings import SUPPORTED_EXTENSIONS
from public_datasets.evaluation.extraction_metrics import normalised_exact_match
from public_datasets.evaluation.report_generator import md_table
from schemas.common import CheckStatus, DocumentType
from schemas.report import AnalysisReport
from utils.values import parse_amount, parse_date

ELEMENTS = ("qr", "barcode", "stamp", "signature")
LABELS = "labels.json"
WARNING_STATUSES = {CheckStatus.MISSING, CheckStatus.UNREADABLE, CheckStatus.NEEDS_REVIEW}
DOCUMENT_KEYS = {"file", "reviewed", "document_type", "fields", "absent_fields", "elements", "has_problem", "notes"}

Analyse = Callable[[bytes, str, date], AnalysisReport]


class LabelError(ValueError):
    """labels.json is missing, malformed or incomplete."""


# --------------------------------------------------------------------------- labels

def documents_in(root: Path) -> list[str]:
    """Supported files under root, as forward-slash paths relative to root."""
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)


def load_labels(root: Path) -> dict[str, Any]:
    path = root / LABELS
    if not path.exists():
        return {"reference_date": date.today().isoformat(), "documents": []}
    try:
        labels = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LabelError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(labels, dict) or not isinstance(labels.get("documents"), list):
        raise LabelError(f'{path} must be an object with a "documents" list.')
    try:
        date.fromisoformat(labels.get("reference_date", ""))
    except (TypeError, ValueError):
        raise LabelError(f'{path}: "reference_date" must be a date such as "2026-12-02".') from None
    seen = set()
    for entry in labels["documents"]:
        validate(entry)
        if entry["file"] in seen:
            raise LabelError(f'{entry["file"]} is labelled twice.')
        seen.add(entry["file"])
    return labels


def validate(entry: dict[str, Any]) -> None:
    name = entry.get("file") if isinstance(entry, dict) else None
    if not isinstance(name, str):
        raise LabelError(f'Every document needs a "file": {entry!r}')
    where = f"labels.json, {name}:"
    if unknown := set(entry) - DOCUMENT_KEYS:
        raise LabelError(f"{where} unknown keys {sorted(unknown)}")
    if not entry.get("reviewed"):
        return  # drafts may be incomplete
    if entry.get("document_type") not in {t.value for t in DocumentType}:
        raise LabelError(f"{where} document_type must be one of {[t.value for t in DocumentType]}")
    fields, absent = entry.get("fields", {}), entry.get("absent_fields", [])
    if not isinstance(fields, dict) or not isinstance(absent, list):
        raise LabelError(f'{where} "fields" must be an object and "absent_fields" a list')
    if empty := [k for k, v in fields.items() if v is None or (isinstance(v, str) and not v.strip())]:
        raise LabelError(f"{where} fill in {empty} or move them to absent_fields")
    if both := set(fields) & set(absent):
        raise LabelError(f"{where} {sorted(both)} are both in fields and in absent_fields")
    elements = entry.get("elements", {})
    if set(elements) - set(ELEMENTS) or any(v not in (True, False, None) for v in elements.values()):
        raise LabelError(f"{where} elements must map {list(ELEMENTS)} to true, false or null")
    if entry.get("has_problem") not in (True, False, None):
        raise LabelError(f"{where} has_problem must be true, false or null")


def _scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float)) and not isinstance(value, bool) and str(value).strip() != ""


def predicted_fields(report: AnalysisReport) -> dict[str, str]:
    """Single-value fields Doxis filled. Tables and lists are not scored."""
    return {k: str(f.value).strip() for k, f in report.extraction.extracted_fields.items() if _scalar(f.value)}


def detected(report: AnalysisReport) -> dict[str, bool]:
    return {e: any(d.element == e and d.detected for d in report.verification.detections) for e in ELEMENTS}


def same(document_type: str, key: str, labelled: Any, predicted: Any) -> bool:
    """Dates compare as dates and amounts as numbers (by the field's kind); everything else as text."""
    kind = next((s.kind for s in fields_for(DocumentType(document_type)) if s.name == key), "text")
    if kind == "date":
        a, b = parse_date(str(labelled)), parse_date(str(predicted))
        if a and b:
            return a == b
    if kind == "amount":
        try:
            return Decimal(parse_amount(str(labelled))) == Decimal(parse_amount(str(predicted)))
        except (TypeError, InvalidOperation):
            pass
    return normalised_exact_match(labelled, predicted)


def draft_entry(name: str, report: AnalysisReport) -> dict[str, Any]:
    """Pre-filled label: Doxis's own reading, plus the type's usual fields left empty to fill in."""
    found = predicted_fields(report)
    usual = {spec.name: None for spec in fields_for(report.extraction.document_type)}
    return {"file": name, "reviewed": False, "document_type": report.extraction.document_type.value,
            "fields": {**usual, **found}, "absent_fields": [], "elements": detected(report),
            "has_problem": None, "notes": ""}


# --------------------------------------------------------------------------- scoring

def score(entry: dict[str, Any], report: AnalysisReport, seconds: float) -> dict[str, Any]:
    predicted = predicted_fields(report)
    fields = {"correct": [], "wrong": [], "missed": [], "spurious": [], "not_scored": []}
    for key, want in entry.get("fields", {}).items():
        if not _scalar(want):
            fields["not_scored"].append(key)
        elif key not in predicted:
            fields["missed"].append(key)
        else:
            fields["correct" if same(entry["document_type"], key, want, predicted[key]) else "wrong"].append(key)
    fields["spurious"] = [k for k in entry.get("absent_fields", []) if k in predicted]
    unlabelled = sorted(set(predicted) - set(entry.get("fields", {})) - set(entry.get("absent_fields", [])))

    found = detected(report)
    elements = {e: _outcome(want, found[e]) for e, want in entry.get("elements", {}).items() if want is not None}
    checks = report.verification.checks
    inconsistencies = sorted({c.rule_id or c.check_name for c in checks if c.status == CheckStatus.MISMATCH})
    warnings = sorted({c.rule_id or c.check_name for c in checks if c.status in WARNING_STATUSES})
    problem = entry.get("has_problem")
    confidences = [b.confidence for p in report.extraction.pages for b in p.text_blocks if b.confidence is not None]
    risk = report.verification.risk_assessment
    return {
        "file": entry["file"],
        "document_type": {"labelled": entry["document_type"], "predicted": report.extraction.document_type.value},
        "fields": fields, "unlabelled_fields": unlabelled,
        "values": {k: {"labelled": entry["fields"][k], "predicted": predicted.get(k)}
                   for k in fields["wrong"] + fields["missed"]},
        "elements": elements,
        "problem": None if problem is None else _outcome(problem, bool(inconsistencies)),
        "inconsistencies": inconsistencies, "warnings": warnings,
        "risk_score": risk.score if risk else None,
        "ocr_engine": sorted({p.ocr_engine for p in report.extraction.pages if p.ocr_engine}),
        "ocr_confidence": round(mean(confidences), 4) if confidences else None,
        "preprocessing": sorted({s for p in report.extraction.pages for s in p.preprocessing_applied}),
        "pages": report.extraction.page_count, "seconds": round(seconds, 2),
    }


def _outcome(expected: bool, actual: bool) -> str:
    return ("tp" if actual else "fn") if expected else ("fp" if actual else "tn")


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _prf(outcomes: list[str]) -> dict[str, Any]:
    c = Counter(outcomes)
    return {"tp": c["tp"], "fp": c["fp"], "fn": c["fn"], "tn": c["tn"],
            "precision": _rate(c["tp"], c["tp"] + c["fp"]), "recall": _rate(c["tp"], c["tp"] + c["fn"]),
            "false_positive_rate": _rate(c["fp"], c["fp"] + c["tn"])}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    types = Counter((r["document_type"]["labelled"], r["document_type"]["predicted"]) for r in rows)
    per_field: dict[str, Counter] = {}
    totals = Counter()
    for r in rows:
        for outcome in ("correct", "wrong", "missed", "spurious"):
            totals[outcome] += len(r["fields"][outcome])
            for key in r["fields"][outcome]:
                per_field.setdefault(f'{r["document_type"]["labelled"]}.{key}', Counter())[outcome] += 1
    labelled = totals["correct"] + totals["wrong"] + totals["missed"]
    clean = [r for r in rows if r["problem"] in ("tn", "fp")]
    confidences = [r["ocr_confidence"] for r in rows if r["ocr_confidence"] is not None]
    return {
        "documents": n,
        "document_type_accuracy": _rate(sum(v for (a, b), v in types.items() if a == b), n),
        "document_type_confusion": [{"labelled": a, "predicted": b, "count": v} for (a, b), v in sorted(types.items())],
        "fields": {**totals, "labelled": labelled, "accuracy": _rate(totals["correct"], labelled),
                   "missed_rate": _rate(totals["missed"], labelled), "wrong_rate": _rate(totals["wrong"], labelled)},
        "per_field": {k: dict(v) for k, v in sorted(per_field.items())},
        "elements": {e: _prf([r["elements"][e] for r in rows if e in r["elements"]]) for e in ELEMENTS},
        "problems": _prf([r["problem"] for r in rows if r["problem"]]),
        "warnings_per_clean_document": round(mean(len(r["warnings"]) for r in clean), 2) if clean else None,
        "clean_documents_with_any_finding": _rate(sum(bool(r["warnings"] or r["inconsistencies"]) for r in clean),
                                                  len(clean)),
        "ocr_confidence_median": round(median(confidences), 4) if confidences else None,
        "straightened_pages": sum(any(s.startswith(("deskewed", "rotated")) for s in r["preprocessing"]) for r in rows),
        "seconds_median": round(median(r["seconds"] for r in rows), 2) if rows else None,
    }


def evaluate(root: Path, analyse: Analyse, *, draft: bool = False,
             progress: Callable[[str], None] = lambda _: None) -> dict[str, Any]:
    """Draft labels for new documents (draft=True) or score the reviewed ones."""
    import time

    root = Path(root)
    if not root.is_dir():
        raise LabelError(f"{root} does not exist. Create it and put the documents there.")
    labels = load_labels(root)
    files = documents_in(root)
    by_file = {e["file"]: e for e in labels["documents"]}
    reference = date.fromisoformat(labels["reference_date"])
    gone = sorted(set(by_file) - set(files))
    errors: dict[str, str] = {}

    if draft:
        new = [f for f in files if f not in by_file]
        for name in new:
            progress(f"drafting {name}")
            try:
                labels["documents"].append(draft_entry(name, analyse((root / name).read_bytes(), name, reference)))
            except ValueError as exc:
                errors[name] = str(exc)
        (root / LABELS).write_text(json.dumps(labels, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"drafted": [f for f in new if f not in errors], "errors": errors, "missing_files": gone,
                "unreviewed": sorted(e["file"] for e in labels["documents"] if not e.get("reviewed"))}

    rows = []
    for entry in labels["documents"]:
        name = entry["file"]
        if not entry.get("reviewed") or name in gone:
            continue
        progress(f"scoring {name}")
        start = time.perf_counter()
        try:
            report = analyse((root / name).read_bytes(), name, reference)
        except ValueError as exc:
            errors[name] = str(exc)
            continue
        rows.append(score(entry, report, time.perf_counter() - start))
    return {"reference_date": labels["reference_date"], "summary": summarise(rows), "documents": rows,
            "errors": errors, "missing_files": gone,
            "unreviewed": sorted(e["file"] for e in labels["documents"] if not e.get("reviewed")),
            "unlabelled_files": sorted(set(files) - set(by_file))}


# --------------------------------------------------------------------------- report

def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.0f}%"


def to_markdown(result: dict[str, Any]) -> str:
    s = result["summary"]; f = s["fields"]
    out = ["# Doxis on real documents", "",
           f"{s['documents']} reviewed documents, reference date {result['reference_date']}. "
           "Values are not shown; see the JSON file (keep it local).", ""]
    if not s["documents"]:
        return "\n".join(out + ["Nothing to score yet: no entry in labels.json has \"reviewed\": true.", ""])
    out += md_table(["Measure", "Result"], [
        ["Document type correct", _pct(s["document_type_accuracy"])],
        ["Fields correct", f"{_pct(f['accuracy'])} of {f['labelled']} ({f['wrong']} wrong, {f['missed']} missed)"],
        ["Fields filled although blank or absent", f["spurious"]],
        ["Documents with a real problem that were flagged", _rate_text(s["problems"], "recall")],
        ["Documents without a problem that were flagged", _rate_text(s["problems"], "false_positive_rate")],
        ["Warnings per document without a problem", _num(s["warnings_per_clean_document"])],
        ["Documents without a problem that show any finding", _pct(s["clean_documents_with_any_finding"])],
        ["Median OCR confidence", _pct(s["ocr_confidence_median"])],
        ["Pages straightened or turned", s["straightened_pages"]],
        ["Median seconds per document", _num(s["seconds_median"], " s")],
    ])
    out += ["## Visual elements", ""] + md_table(["Element", "Found when present", "Found when absent", "Counts (tp/fp/fn/tn)"], [
        [e, _rate_text(v, "recall"), _rate_text(v, "false_positive_rate"), f"{v['tp']}/{v['fp']}/{v['fn']}/{v['tn']}"]
        for e, v in s["elements"].items()])
    wrong_types = [c for c in s["document_type_confusion"] if c["labelled"] != c["predicted"]]
    if wrong_types:
        out += ["## Document types read wrongly", ""] + md_table(["Labelled", "Read as", "Documents"],
                                                                [[c["labelled"], c["predicted"], c["count"]] for c in wrong_types])
    weak = {k: v for k, v in s["per_field"].items() if v.get("wrong") or v.get("missed") or v.get("spurious")}
    if weak:
        out += ["## Fields with errors", ""] + md_table(["Field", "Correct", "Wrong", "Missed", "Spurious"], [
            [k, v.get("correct", 0), v.get("wrong", 0), v.get("missed", 0), v.get("spurious", 0)] for k, v in weak.items()])
    out += ["## Per document", ""] + md_table(["File", "Type", "Fields wrong / missed", "Elements wrong", "Problem", "Findings"], [
        [r["file"], "ok" if r["document_type"]["labelled"] == r["document_type"]["predicted"] else
         f'read as {r["document_type"]["predicted"]}',
         ", ".join(r["fields"]["wrong"] + [f"{k} (missed)" for k in r["fields"]["missed"]]) or "-",
         ", ".join(f"{e} ({o})" for e, o in r["elements"].items() if o in ("fp", "fn")) or "-",
         {"tp": "flagged", "fn": "NOT flagged", "fp": "false alarm", "tn": "-", None: "not labelled"}[r["problem"]],
         ", ".join(r["inconsistencies"] + r["warnings"]) or "-"] for r in result["documents"]])
    for title, items in (("Could not be processed", [f"{k}: {v}" for k, v in result["errors"].items()]),
                         ("Labelled but the file is missing", result["missing_files"]),
                         ("Not reviewed yet (not scored)", result["unreviewed"]),
                         ("Files without a label (run with --draft)", result["unlabelled_files"])):
        if items:
            out += [f"## {title}", "", *(f"- {i}" for i in items), ""]
    return "\n".join(out)


def _num(value: float | None, unit: str = "") -> str:
    return "n/a" if value is None else f"{value:.2f}".rstrip("0").rstrip(".") + unit


def _rate_text(prf: dict[str, Any], key: str) -> str:
    den = prf["tp"] + prf["fn"] if key == "recall" else prf["fp"] + prf["tn"]
    num = prf["tp"] if key == "recall" else prf["fp"]
    return "n/a" if not den else f"{_pct(prf[key])} ({num} of {den})"
