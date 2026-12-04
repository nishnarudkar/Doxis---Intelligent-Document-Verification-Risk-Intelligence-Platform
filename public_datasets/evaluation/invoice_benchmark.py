
"""
Evaluation of the verification team's 300 synthetic invoices.

Runs the real DOXIS analysis pipeline and compares its findings
against the dataset ground truth.

Important:
- expected_review is not a fraud label.
- Missing and unreadable visual elements are treated separately.
- Unsupported visual cases are excluded from binary presence scoring.
- Metadata anomalies indicate review priority, not confirmed fraud.
- All four visual elements are required by this controlled invoice benchmark.
"""

from __future__ import annotations

import hashlib
import json
import time

from datetime import date
from pathlib import Path
from typing import Any

from modules.document_intelligence.ingestion import DocumentError
from modules.integration.analysis import analyze_document

from public_datasets.evaluation.extraction_metrics import precision_recall_f1
from public_datasets.evaluation.predictors import environment_versions
from public_datasets.evaluation.report_generator import md_table, stamp

from public_datasets.evaluation.synthetic_benchmark import (
    BenchmarkError,
    counts,
    failed,
    presence as score_presence,
    raised,
    tally,
)

from utils.values import canonical_value, parse_date


# ---------------------------------------------------------------------
# 1. Evaluation configuration
# ---------------------------------------------------------------------

CONDITIONS = {
    "qr_data_mismatch": ("qr_data_mismatch",),
    "invalid_date": ("invalid_date",),
    "metadata_anomaly": ("metadata_review_indicator",),
}

# Controlled synthetic invoice benchmark policy:
# every invoice is expected to contain these four visual elements.
PRESENCE = ("qr", "barcode", "stamp", "signature")

FIELDS = {
    "document_id": "invoice_number",
    "date": "invoice_date",
    "amount": "total_amount",
}

FIELD_KINDS = {
    "document_id": "text",
    "date": "date",
    "amount": "amount",
}


# ---------------------------------------------------------------------
# 2. Ground-truth validation
# ---------------------------------------------------------------------

def _validate_dataset(cases: Any) -> list[dict[str, Any]]:
    """Validate the structure of the ground-truth dataset."""

    if not isinstance(cases, list):
        raise BenchmarkError(
            "Ground truth must contain a JSON list of invoice records."
        )

    required_keys = {
        "category",
        "file",
        "sha256",
        "printed_fields",
        "qr_fields",
        "expected",
    }

    for index, case in enumerate(cases):

        if not isinstance(case, dict):
            raise BenchmarkError(
                f"Record {index} must be a JSON object."
            )

        missing = required_keys - set(case)

        if missing:
            raise BenchmarkError(
                f"Record {index} is missing keys: {sorted(missing)}"
            )

        if not isinstance(case["category"], str):
            raise BenchmarkError(
                f"Record {index} has an invalid category."
            )

        if not isinstance(case["file"], str):
            raise BenchmarkError(
                f"Record {index} has an invalid file path."
            )

        if not isinstance(case["sha256"], str):
            raise BenchmarkError(
                f"Record {index} has an invalid SHA256 value."
            )

        if not isinstance(case["printed_fields"], dict):
            raise BenchmarkError(
                f"Record {index} has invalid printed_fields."
            )

        if not isinstance(case["expected"], dict):
            raise BenchmarkError(
                f"Record {index} has invalid expected labels."
            )

        missing_fields = set(FIELDS) - set(case["printed_fields"])

        if missing_fields:
            raise BenchmarkError(
                f"Record {index} is missing printed fields: "
                f"{sorted(missing_fields)}"
            )

        for element in PRESENCE:

            key = f"{element}_present"

            if key not in case["expected"]:
                raise BenchmarkError(
                    f"Record {index} is missing expected.{key}."
                )

        if "metadata_anomaly" not in case["expected"]:
            raise BenchmarkError(
                f"Record {index} is missing metadata_anomaly."
            )

    return cases


# ---------------------------------------------------------------------
# 3. Expected anomaly calculation
# ---------------------------------------------------------------------

def _expected(case: dict[str, Any]) -> dict[str, bool]:
    """
    Calculate anomaly labels from printed fields and QR ground truth.

    QR mismatch is measurable only when QR data exists and is readable.
    """

    printed = case["printed_fields"]
    qr = case["qr_fields"]
    labels = case["expected"]

    qr_mismatch = False

    if isinstance(qr, dict) and labels.get("qr_readable") is True:

        for field, kind in FIELD_KINDS.items():

            printed_value = canonical_value(
                kind,
                printed[field],
            )

            qr_value = canonical_value(
                kind,
                qr.get(field),
            )

            if printed_value != qr_value:
                qr_mismatch = True
                break

    return {
        "qr_data_mismatch": qr_mismatch,
        "invalid_date": parse_date(printed["date"]) is None,
        "metadata_anomaly": bool(labels["metadata_anomaly"]),
    }


# ---------------------------------------------------------------------
# 4. Decoded-value comparison
# ---------------------------------------------------------------------

def _decoded_text(value: Any) -> str:
    """Normalize decoded QR/barcode content into text."""

    if value is None:
        return ""

    if isinstance(value, dict):
        return json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )

    return str(value).strip()


def _decoded_matches(expected: Any, actual: Any) -> bool:
    """Check whether an expected identifier exists in decoded data."""

    wanted = _decoded_text(expected)
    received = _decoded_text(actual)

    if not wanted or not received:
        return False

    return wanted.casefold() in received.casefold()


# ---------------------------------------------------------------------
# 5. Metric calculation
# ---------------------------------------------------------------------

def _scored_metrics(
    table: dict[str, dict[str, int]],
) -> dict[str, dict[str, Any]]:
    """Calculate precision, recall, F1 and false-positive rate."""

    result = {}

    for name, values in table.items():

        tp = values["tp"]
        fp = values["fp"]
        fn = values["fn"]
        tn = values["tn"]

        metrics = precision_recall_f1(tp, fp, fn)

        denominator = fp + tn

        fpr = (
            round(fp / denominator, 4)
            if denominator
            else None
        )

        result[name] = {
            **values,
            **metrics,
            "false_positive_rate": fpr,
            "total_scored": tp + fp + fn + tn,
        }

    return result


# ---------------------------------------------------------------------
# 6. Sample-level visual diagnostics
# ---------------------------------------------------------------------

def _visual_outcome(
    verification: Any,
    element: str,
    expected_present: bool,
    expected_readability: Any,
) -> dict[str, Any]:
    """
    Compare expected and actual visual presence.

    Unsupported cases are excluded from binary scoring, consistent
    with the shared synthetic benchmark scoring helper.
    """

    found = [
        detection
        for detection in verification.detections
        if detection.element == element
    ]

    actual_detected = any(
        detection.detected
        for detection in found
    )

    detector_unsupported = (
        not actual_detected
        and (
            not found
            or any(failed(detection) for detection in found)
        )
    )

    if expected_present and expected_readability is False:
        outcome = "unsupported"

    elif detector_unsupported:
        outcome = "unsupported"

    elif expected_present and actual_detected:
        outcome = "tp"

    elif expected_present and not actual_detected:
        outcome = "fn"

    elif not expected_present and actual_detected:
        outcome = "fp"

    else:
        outcome = "tn"

    return {
        "expected_present": expected_present,
        "actual_detected": actual_detected,
        "expected_readable": expected_readability,
        "outcome": outcome,
        "detection_count": len(found),
        "detections": [
            {
                "detected": bool(detection.detected),
                "page_number": getattr(
                    detection,
                    "page_number",
                    None,
                ),
                "method": getattr(
                    detection,
                    "method",
                    None,
                ),
                "has_decoded_data": bool(
                    getattr(detection, "decoded_data", None)
                ),
            }
            for detection in found
        ],
    }


# ---------------------------------------------------------------------
# 7. Main invoice evaluation
# ---------------------------------------------------------------------

def evaluate_invoices(
    root: Path,
    *,
    reference_date: date,
    text_source: str = "text_layer",
    use_llm: bool = False,
    ocr: Any = None,
    limit_per_category: int | None = None,
) -> dict[str, Any]:
    """
    Run the real DOXIS pipeline and evaluate synthetic invoices.

    Returns:
        Benchmark metrics, sample-level visual diagnostics,
        skipped documents, extraction accuracy, risk scores
        and execution time.
    """

    started = time.perf_counter()

    root = Path(root).resolve()

    if limit_per_category is not None and limit_per_category < 1:
        raise BenchmarkError(
            "limit_per_category must be greater than zero."
        )

    ground_truth_path = root / "data" / "ground_truth.json"

    try:
        cases = json.loads(
            ground_truth_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise BenchmarkError(
            f"Cannot read {ground_truth_path}: {exc}"
        ) from exc

    cases = _validate_dataset(cases)

    # -------------------------------------------------------------
    # Metric storage
    # -------------------------------------------------------------

    conditions = {
        name: counts()
        for name in CONDITIONS
    }

    presence = {
        element: counts()
        for element in PRESENCE
    }

    decoding = {
        element: {
            "readable": 0,
            "decoded_correctly": 0,
            "decoded_incorrectly": 0,
        }
        for element in ("qr", "barcode")
    }

    fields = {
        name: {
            "n": 0,
            "correct": 0,
            "incorrect": 0,
            "missing_extraction": 0,
        }
        for name in FIELDS
    }

    categories: dict[str, dict[str, Any]] = {}
    sample_results: list[dict[str, Any]] = []

    seen: dict[str, int] = {}

    evaluated = 0
    skips: dict[str, int] = {}

    def skip(reason: str) -> None:
        skips[reason] = skips.get(reason, 0) + 1

    # -------------------------------------------------------------
    # Process invoices
    # -------------------------------------------------------------

    for case in cases:

        category = case["category"]

        seen[category] = seen.get(category, 0) + 1

        if (
            limit_per_category is not None
            and seen[category] > limit_per_category
        ):
            continue

        # ---------------------------------------------------------
        # A. File path validation
        # ---------------------------------------------------------

        try:
            path = (root / case["file"]).resolve()

            # Keep compatibility with existing tests:
            # outside-root paths are reported as document_missing.
            if not path.is_relative_to(root):
                skip("document_missing")
                continue

            if not path.is_file():
                skip("document_missing")
                continue

            content = path.read_bytes()

        except OSError:
            skip("document_read_error")
            continue

        # ---------------------------------------------------------
        # B. SHA256 integrity validation
        # ---------------------------------------------------------

        actual_hash = hashlib.sha256(content).hexdigest()

        if actual_hash.lower() != case["sha256"].lower():
            skip("hash_mismatch")
            continue

        # ---------------------------------------------------------
        # C. Run actual document pipeline
        # ---------------------------------------------------------

        try:
            report = analyze_document(
                content,
                path.name,
                expected_elements=PRESENCE,
                today=reference_date,
                ocr=ocr,
                use_llm=use_llm,
                text_source=text_source,
            ).report

        except DocumentError:
            skip("document_error")
            continue

        except Exception:
            skip("pipeline_error")
            continue

        extraction = report.extraction

        if not extraction.raw_text.strip():
            skip("no_text")
            continue

        if (
            extraction.pages
            and all(
                page.ocr_engine == "unavailable"
                for page in extraction.pages
            )
        ):
            skip("ocr_unavailable")
            continue

        evaluated += 1

        verification = report.verification
        expected = _expected(case)
        labels = case["expected"]

        document_id = (
            case.get("document_id")
            or Path(case["file"]).stem
        )

        # ---------------------------------------------------------
        # D. Verification conditions
        # ---------------------------------------------------------

        for name, rules in CONDITIONS.items():

            actual = raised(
                verification,
                rules,
                weak=(name == "metadata_anomaly"),
            )

            tally(
                conditions[name],
                expected[name],
                actual,
            )

        # ---------------------------------------------------------
        # E. Visual presence and diagnostics
        # ---------------------------------------------------------

        visual_outcomes = {}

        for element in PRESENCE:

            expected_present = bool(
                labels[f"{element}_present"]
            )

            clear = labels.get(
                f"{element}_readable",
                labels.get(f"{element}_clear"),
            )

            visual_result = _visual_outcome(
                verification,
                element,
                expected_present,
                clear,
            )

            visual_outcomes[element] = visual_result

            # Keep the existing shared scoring semantics.
            if (
                expected_present
                and clear is False
            ):
                presence[element]["unsupported"] += 1

            else:
                score_presence(
                    presence[element],
                    expected_present,
                    verification,
                    element,
                )

            # -----------------------------------------------------
            # QR/barcode decoding metrics
            # -----------------------------------------------------

            if element not in decoding:
                continue

            if labels.get(f"{element}_readable") is not True:
                continue

            decoding[element]["readable"] += 1

            found = [
                detection
                for detection in verification.detections
                if (
                    detection.element == element
                    and detection.detected
                    and detection.decoded_data
                )
            ]

            actual_data = [
                detection.decoded_data
                for detection in found
            ]

            if element == "barcode":
                wanted = case.get("barcode_expected_value")

            else:
                wanted = (case.get("qr_fields") or {}).get(
                    "document_id"
                )

            correct = any(
                _decoded_matches(wanted, data)
                for data in actual_data
            )

            if correct:
                decoding[element]["decoded_correctly"] += 1
            else:
                decoding[element]["decoded_incorrectly"] += 1

        # ---------------------------------------------------------
        # F. Field extraction
        # ---------------------------------------------------------

        for key, extraction_name in FIELDS.items():

            fields[key]["n"] += 1

            extracted = extraction.extracted_fields.get(
                extraction_name
            )

            if extracted is None:
                fields[key]["missing_extraction"] += 1
                fields[key]["incorrect"] += 1
                continue

            kind = FIELD_KINDS[key]

            actual_value = canonical_value(
                kind,
                extracted.value,
            )

            expected_value = canonical_value(
                kind,
                case["printed_fields"][key],
            )

            if actual_value == expected_value:
                fields[key]["correct"] += 1
            else:
                fields[key]["incorrect"] += 1

        # ---------------------------------------------------------
        # G. Category-wise risk assessment
        # ---------------------------------------------------------

        row = categories.setdefault(
            category,
            {
                "documents": 0,
                "with_findings": 0,
                "score_sum": 0,
                "minimum_score": None,
                "maximum_score": None,
            },
        )

        risk_score = verification.risk_assessment.score

        row["documents"] += 1
        row["score_sum"] += risk_score
        row["with_findings"] += risk_score > 0

        if row["minimum_score"] is None:

            row["minimum_score"] = risk_score
            row["maximum_score"] = risk_score

        else:

            row["minimum_score"] = min(
                row["minimum_score"],
                risk_score,
            )

            row["maximum_score"] = max(
                row["maximum_score"],
                risk_score,
            )

        # ---------------------------------------------------------
        # H. Save sample-level results
        # ---------------------------------------------------------

        sample_results.append(
            {
                "document_id": document_id,
                "file": case["file"],
                "category": category,
                "visual_outcomes": visual_outcomes,
                "risk_score": risk_score,
            }
        )

    # -----------------------------------------------------------------
    # 8. Final metrics
    # -----------------------------------------------------------------

    condition_results = _scored_metrics(conditions)
    presence_results = _scored_metrics(presence)

    field_results = {}

    for name, values in fields.items():

        n = values["n"]

        field_results[name] = {
            **values,
            "accuracy": (
                round(values["correct"] / n, 4)
                if n
                else None
            ),
        }

    category_results = {}

    for name, values in categories.items():

        documents = values["documents"]

        category_results[name] = {
            "documents": documents,
            "with_findings": values["with_findings"],
            "mean_score": round(
                values["score_sum"] / documents,
                2,
            ),
            "minimum_score": values["minimum_score"],
            "maximum_score": values["maximum_score"],
        }

    elapsed_seconds = round(
        time.perf_counter() - started,
        3,
    )

    result = {
        "dataset_name": "synthetic_invoices",
        "total_samples": len(cases),
        "evaluated_samples": evaluated,
        "skipped_samples": sum(skips.values()),
        "skip_reasons": skips,
        "conditions": condition_results,
        "presence": presence_results,
        "decoding": decoding,
        "fields": field_results,
        "categories": category_results,
        "samples": sample_results,
        "config": {
            "text_source": text_source,
            "use_llm": use_llm,
            "reference_date": reference_date.isoformat(),
            "limit_per_category": limit_per_category,
            "expected_elements": list(PRESENCE),
        },
        "versions": environment_versions(use_llm),
        "elapsed_seconds": elapsed_seconds,
    }

    return stamp(result)


# ---------------------------------------------------------------------
# 9. Markdown report
# ---------------------------------------------------------------------

def to_markdown(report: dict[str, Any]) -> str:
    """Generate a readable Markdown benchmark report."""

    columns = (
        "tp",
        "fp",
        "fn",
        "tn",
        "unsupported",
        "precision",
        "recall",
        "f1",
        "false_positive_rate",
    )

    lines = [
        "# DOXIS Synthetic Invoice Evaluation",
        "",
        (
            f"Evaluated **{report['evaluated_samples']}** "
            f"of **{report['total_samples']}** documents."
        ),
        f"Skipped: **{report['skipped_samples']}**.",
        f"Execution time: **{report['elapsed_seconds']} seconds**.",
        f"Text source: **{report['config']['text_source']}**.",
        "",
        "## Skipped documents",
        "",
    ]

    if report["skip_reasons"]:

        lines += md_table(
            ["Reason", "Count"],
            [
                [name, count]
                for name, count in report["skip_reasons"].items()
            ],
        )

    else:
        lines.append("No documents were skipped.")

    lines.append("")

    # -------------------------------------------------------------
    # Verification and visual metrics
    # -------------------------------------------------------------

    for title, key in (
        ("Verification conditions", "conditions"),
        ("Visual presence", "presence"),
    ):

        lines += [
            f"## {title}",
            "",
        ]

        rows = [
            [
                name,
                *[
                    values.get(column)
                    for column in columns
                ],
            ]
            for name, values in report[key].items()
        ]

        lines += md_table(
            ["Item", *columns],
            rows,
        )

        lines.append("")

    # -------------------------------------------------------------
    # QR and barcode decoding
    # -------------------------------------------------------------

    lines += [
        "## QR and barcode decoding",
        "",
    ]

    lines += md_table(
        [
            "Code",
            "Readable",
            "Decoded correctly",
            "Decoded incorrectly",
        ],
        [
            [
                name,
                values["readable"],
                values["decoded_correctly"],
                values["decoded_incorrectly"],
            ]
            for name, values in report["decoding"].items()
        ],
    )

    lines.append("")

    # -------------------------------------------------------------
    # Field extraction
    # -------------------------------------------------------------

    lines += [
        "## Field extraction",
        "",
    ]

    lines += md_table(
        [
            "Field",
            "Samples",
            "Correct",
            "Incorrect",
            "Missing extraction",
            "Accuracy",
        ],
        [
            [
                name,
                values["n"],
                values["correct"],
                values["incorrect"],
                values["missing_extraction"],
                values["accuracy"],
            ]
            for name, values in report["fields"].items()
        ],
    )

    lines.append("")

    # -------------------------------------------------------------
    # Risk assessment
    # -------------------------------------------------------------

    lines += [
        "## Review priority by category",
        "",
    ]

    lines += md_table(
        [
            "Category",
            "Documents",
            "With findings",
            "Mean score",
            "Minimum score",
            "Maximum score",
        ],
        [
            [
                name,
                values["documents"],
                values["with_findings"],
                values["mean_score"],
                values["minimum_score"],
                values["maximum_score"],
            ]
            for name, values in report["categories"].items()
        ],
    )

    lines.append("")

    # -------------------------------------------------------------
    # Sample-level false positives and false negatives
    # -------------------------------------------------------------

    diagnostic_rows = []

    for sample in report.get("samples", []):

        for element, outcome in sample.get(
            "visual_outcomes",
            {},
        ).items():

            if outcome["outcome"] not in ("fp", "fn"):
                continue

            diagnostic_rows.append(
                [
                    sample["document_id"],
                    sample["category"],
                    element,
                    outcome["expected_present"],
                    outcome["actual_detected"],
                    outcome["outcome"],
                ]
            )

    lines += [
        "## Visual detection errors",
        "",
    ]

    if diagnostic_rows:

        lines += md_table(
            [
                "Document ID",
                "Category",
                "Element",
                "Expected",
                "Detected",
                "Outcome",
            ],
            diagnostic_rows,
        )

    else:
        lines.append(
            "No scored visual false positives or false negatives."
        )

    lines.append("")

    # -------------------------------------------------------------
    # Evaluation notes
    # -------------------------------------------------------------

    lines += [
        "## Evaluation notes",
        "",
        "- Precision measures how many flagged cases were correct.",
        "- Recall measures how many expected anomalies were detected.",
        "- F1 balances precision and recall.",
        "- False-positive rate measures false alarms among normal cases.",
        "- Unsupported visual cases are excluded from binary presence scoring.",
        "- All four visual elements are required by this synthetic invoice benchmark.",
        "- Metadata anomalies indicate review priority, not confirmed fraud.",
        "- Synthetic benchmark performance does not establish real-world accuracy.",
        "",
        f"> **Disclaimer:** {report['disclaimer']}",
        "",
    ]

    return "\n".join(lines)
