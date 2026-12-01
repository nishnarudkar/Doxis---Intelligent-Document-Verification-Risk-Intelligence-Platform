"""Evaluation on the verification team's 300 synthetic invoices (scripts/generate_dataset.py).

Expects a directory with ``data/ground_truth.json`` and the PDFs it names. Runs the real
pipeline and compares findings with the intended conditions. Only conditions the labels
determine are scored; "expected_review" is not a fraud label and is not used as one.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

from modules.document_intelligence.ingestion import DocumentError
from modules.integration.analysis import analyze_document
from public_datasets.evaluation.extraction_metrics import precision_recall_f1
from public_datasets.evaluation.predictors import environment_versions
from public_datasets.evaluation.report_generator import md_table, stamp
from public_datasets.evaluation.synthetic_benchmark import BenchmarkError, counts, presence as score_presence, raised, tally
from utils.values import canonical_value, parse_date

# Printed values contradict the QR payload or are impossible. If the QR code is absent
# the contradiction cannot be observed, which the labels account for.
CONDITIONS = {
    "qr_data_mismatch": ("qr_data_mismatch",),
    "invalid_date": ("invalid_date",),
    "metadata_anomaly": ("metadata_review_indicator",),
}
PRESENCE = ("qr", "barcode", "stamp", "signature")
FIELDS = {"document_id": "invoice_number", "date": "invoice_date", "amount": "total_amount"}


def _expected(case: dict[str, Any]) -> dict[str, bool]:
    printed, qr = case["printed_fields"], case["qr_fields"]
    readable = bool(case["expected"]["qr_readable"])
    return {
        "qr_data_mismatch": bool(qr) and readable and any(printed[k] != qr[k] for k in FIELDS),
        "invalid_date": parse_date(printed["date"]) is None,
        "metadata_anomaly": bool(case["expected"]["metadata_anomaly"]),
    }


def evaluate_invoices(root: Path, *, reference_date: date, text_source: str = "text_layer", use_llm: bool = False,
                      ocr: Any = None, limit_per_category: int | None = None) -> dict[str, Any]:
    root = Path(root).resolve()
    try:
        cases = json.loads((root / "data" / "ground_truth.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BenchmarkError(f"Cannot read {root / 'data' / 'ground_truth.json'}: {exc}") from exc
    conditions = {c: counts() for c in CONDITIONS}
    presence = {e: counts() for e in PRESENCE}
    decoded = {e: {"readable": 0, "decoded_correctly": 0} for e in ("qr", "barcode")}
    fields = {f: {"n": 0, "correct": 0} for f in FIELDS}
    categories: dict[str, dict[str, int]] = {}
    seen: dict[str, int] = {}
    evaluated, skips = 0, {}
    for case in cases:
        category = case["category"]
        seen[category] = seen.get(category, 0) + 1
        if limit_per_category and seen[category] > limit_per_category:
            continue
        path = (root / case["file"]).resolve()
        reason = None
        if not path.is_relative_to(root) or not path.is_file():
            reason = "document_missing"
        elif hashlib.sha256(content := path.read_bytes()).hexdigest() != case["sha256"]:
            reason = "hash_mismatch"
        if reason:
            skips[reason] = skips.get(reason, 0) + 1
            continue
        try:
            report = analyze_document(content, path.name, today=reference_date, ocr=ocr, use_llm=use_llm,
                                      text_source=text_source).report
        except DocumentError:
            skips["document_error"] = skips.get("document_error", 0) + 1
            continue
        if not report.extraction.raw_text.strip() or all(p.ocr_engine == "unavailable" for p in report.extraction.pages):
            skips["no_text"] = skips.get("no_text", 0) + 1
            continue
        evaluated += 1
        verification = report.verification
        expected = _expected(case)
        for name, rules in CONDITIONS.items():
            tally(conditions[name], expected[name], raised(verification, rules, weak=name == "metadata_anomaly"))
        for element in PRESENCE:
            found = [d for d in verification.detections if d.element == element and d.detected]
            # An unreadable code or unclear mark has no defined presence expectation.
            clear = case["expected"].get(f"{element}_readable", case["expected"].get(f"{element}_clear"))
            if case["expected"][f"{element}_present"] and not clear:
                presence[element]["unsupported"] += 1
            else:
                score_presence(presence[element], case["expected"][f"{element}_present"], verification, element)
            if element in decoded and case["expected"][f"{element}_readable"]:
                decoded[element]["readable"] += 1
                data = next((d.decoded_data for d in found if d.decoded_data), "")
                want = case["barcode_expected_value"] if element == "barcode" else case["qr_fields"]["document_id"]
                decoded[element]["decoded_correctly"] += want in data
        for key, name in FIELDS.items():
            fields[key]["n"] += 1
            got = report.extraction.extracted_fields.get(name)
            kind = {"date": "date", "amount": "amount"}.get(key, "text")
            fields[key]["correct"] += bool(got) and canonical_value(kind, got.value) == canonical_value(
                kind, case["printed_fields"][key])
        row = categories.setdefault(category, {"documents": 0, "with_findings": 0, "score_sum": 0})
        row["documents"] += 1
        row["score_sum"] += verification.risk_assessment.score
        row["with_findings"] += verification.risk_assessment.score > 0

    def scored(table: dict[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
        return {k: {**c, **precision_recall_f1(c["tp"], c["fp"], c["fn"])} for k, c in table.items()}

    return stamp({
        "dataset_name": "synthetic_invoices", "total_samples": len(cases), "evaluated_samples": evaluated,
        "skip_reasons": skips, "conditions": scored(conditions), "presence": scored(presence), "decoding": decoded,
        "fields": {k: {**v, "accuracy": round(v["correct"] / v["n"], 4) if v["n"] else None} for k, v in fields.items()},
        "categories": {k: {"documents": v["documents"], "with_findings": v["with_findings"],
                           "mean_score": round(v["score_sum"] / v["documents"], 1)} for k, v in categories.items()},
        "config": {"text_source": text_source, "use_llm": use_llm, "reference_date": reference_date.isoformat(),
                   "limit_per_category": limit_per_category},
        "versions": environment_versions(use_llm), "elapsed_seconds": 0.0,
    })


def to_markdown(report: dict[str, Any]) -> str:
    cols = ("tp", "fp", "fn", "tn", "unsupported", "precision", "recall", "f1")
    lines = ["# Doxis synthetic invoices — evaluation", "", f"Evaluated {report['evaluated_samples']} of "
             f"{report['total_samples']} (skipped: {report['skip_reasons'] or 'none'}). "
             f"Text source: {report['config']['text_source']}.", ""]
    for title, key in (("Verification conditions", "conditions"), ("Visual presence", "presence")):
        lines += [f"## {title}", "", *md_table(["Item", *cols], [[k, *(v[c] for c in cols)] for k, v in report[key].items()])]
    lines += ["## Code decoding", "", *md_table(["Code", "Readable", "Decoded correctly"],
                                               [[k, v["readable"], v["decoded_correctly"]] for k, v in report["decoding"].items()]),
              "## Field extraction", "", *md_table(["Field", "N", "Correct", "Accuracy"],
                                                  [[k, v["n"], v["correct"], v["accuracy"]] for k, v in report["fields"].items()]),
              "## Review priority by category", "",
              *md_table(["Category", "Documents", "With findings", "Mean score"],
                        [[k, v["documents"], v["with_findings"], v["mean_score"]] for k, v in report["categories"].items()]),
              f"> **Note:** {report['disclaimer']}", ""]
    return "\n".join(lines)
