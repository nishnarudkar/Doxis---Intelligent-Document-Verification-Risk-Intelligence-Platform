"""Evaluation report generator.

Generates three output formats from a DatasetEvaluationResult:
1. JSON  — full structured report (machine-readable)
2. CSV   — flat metrics summary (spreadsheet-friendly)
3. Markdown — human-readable report with sections and tables

All reports include:
- Dataset name and sample counts
- Metric values and what was skipped
- Configuration snapshot
- Execution timestamp
- OCR engine and model version where available
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

from public_datasets.evaluation.evaluation_runner import DatasetEvaluationResult


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fmt(val: Any) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


# ---------------------------------------------------------------------------
# JSON report
# ---------------------------------------------------------------------------

def to_json(result: DatasetEvaluationResult, indent: int = 2) -> str:
    """Serialise the full evaluation result to a JSON string."""
    payload = result.to_dict()
    payload["generated_at"] = _now_iso()
    return json.dumps(payload, indent=indent, ensure_ascii=False)


# ---------------------------------------------------------------------------
# CSV report
# ---------------------------------------------------------------------------

def to_csv(result: DatasetEvaluationResult) -> str:
    """Generate a flat CSV metrics summary."""
    buf = StringIO()
    writer = csv.writer(buf)

    writer.writerow(["metric", "value", "notes"])
    writer.writerow(["generated_at", _now_iso(), ""])
    writer.writerow(["dataset_name", result.dataset_name, ""])
    writer.writerow(["total_samples", result.total_samples, ""])
    writer.writerow(["evaluated_samples", result.evaluated_samples, ""])
    writer.writerow(["skipped_samples", result.skipped_samples, ""])
    writer.writerow(["elapsed_seconds", _fmt(result.elapsed_seconds), ""])

    # OCR
    ocr = result.ocr_metrics.to_dict()
    writer.writerow(["ocr_evaluated", ocr.get("evaluated_count", 0), "samples with OCR GT"])
    writer.writerow(["ocr_skipped", ocr.get("skipped_count", 0), "samples without OCR GT"])
    writer.writerow(["mean_cer", _fmt(ocr.get("mean_cer")), "lower is better"])
    writer.writerow(["mean_wer", _fmt(ocr.get("mean_wer")), "lower is better"])

    # Classification
    cls = result.classification_metrics.to_dict()
    writer.writerow(["classification_accuracy", _fmt(cls.get("accuracy")), ""])
    macros = cls.get("macro_averages", {})
    writer.writerow(["classification_macro_precision", _fmt(macros.get("precision")), ""])
    writer.writerow(["classification_macro_recall", _fmt(macros.get("recall")), ""])
    writer.writerow(["classification_macro_f1", _fmt(macros.get("f1")), ""])

    # BBox
    bbox = result.bbox_metrics.to_dict()
    writer.writerow(["bbox_mean_iou", _fmt(bbox.get("mean_iou")), ""])
    writer.writerow(["bbox_precision", _fmt(bbox.get("precision")), ""])
    writer.writerow(["bbox_recall", _fmt(bbox.get("recall")), ""])
    writer.writerow(["bbox_f1", _fmt(bbox.get("f1")), ""])

    # Extraction per-field
    if result.extraction_metrics:
        for fm in result.extraction_metrics.to_dict().get("per_field", []):
            field_name = fm.get("field_name", "unknown")
            writer.writerow([f"extraction_{field_name}_em", _fmt(fm.get("exact_match")), ""])
            writer.writerow([f"extraction_{field_name}_nem", _fmt(fm.get("normalised_exact_match")), ""])
            writer.writerow([f"extraction_{field_name}_f1", _fmt(fm.get("f1")), ""])

    return buf.getvalue()


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    sep = " | ".join("---" for _ in headers)
    head = " | ".join(headers)
    body = "\n".join(" | ".join(_fmt(cell) for cell in row) for row in rows)
    return f"| {head} |\n| {sep} |\n" + "\n".join(f"| {r} |" for r in body.splitlines()) + "\n"


def to_markdown(result: DatasetEvaluationResult) -> str:
    """Generate a human-readable Markdown evaluation report."""
    lines: list[str] = []

    lines.append(f"# Doxis Evaluation Report — {result.dataset_name}\n")
    lines.append(f"**Generated:** {_now_iso()}  ")
    lines.append(f"**Elapsed:** {result.elapsed_seconds:.1f}s\n")

    # Summary
    lines.append("## Summary\n")
    lines.append(f"| Metric | Value |")
    lines.append(f"| --- | --- |")
    lines.append(f"| Total samples | {result.total_samples} |")
    lines.append(f"| Evaluated | {result.evaluated_samples} |")
    lines.append(f"| Skipped | {result.skipped_samples} |")
    if result.skip_reasons:
        for reason, count in result.skip_reasons.items():
            lines.append(f"| Skipped ({reason}) | {count} |")
    lines.append("")

    # Configuration
    lines.append("## Configuration\n")
    for k, v in result.config.items():
        lines.append(f"- **{k}**: {v}")
    lines.append("")

    # OCR metrics
    lines.append("## OCR Metrics\n")
    ocr = result.ocr_metrics.to_dict()
    if ocr.get("evaluated_count", 0) == 0:
        lines.append("*No OCR ground truth available for this dataset.*\n")
    else:
        lines.append(f"| Metric | Value |")
        lines.append(f"| --- | --- |")
        lines.append(f"| Evaluated samples | {ocr.get('evaluated_count')} |")
        lines.append(f"| Skipped (no GT) | {ocr.get('skipped_count')} |")
        lines.append(f"| Mean CER | {_fmt(ocr.get('mean_cer'))} |")
        lines.append(f"| Mean WER | {_fmt(ocr.get('mean_wer'))} |")
        lines.append("")
        lines.append("> CER = Character Error Rate (lower is better). "
                     "WER = Word Error Rate (lower is better).\n")

    # Classification metrics
    lines.append("## Classification Metrics\n")
    cls = result.classification_metrics.to_dict()
    if cls.get("evaluated_count", 0) == 0:
        lines.append("*No classification ground truth available for this dataset.*\n")
    else:
        macros = cls.get("macro_averages", {})
        lines.append(f"| Metric | Value |")
        lines.append(f"| --- | --- |")
        lines.append(f"| Accuracy | {_fmt(cls.get('accuracy'))} |")
        lines.append(f"| Macro Precision | {_fmt(macros.get('precision'))} |")
        lines.append(f"| Macro Recall | {_fmt(macros.get('recall'))} |")
        lines.append(f"| Macro F1 | {_fmt(macros.get('f1'))} |")
        lines.append("")

        per_class = cls.get("per_class", [])
        if per_class:
            lines.append("### Per-class Metrics\n")
            lines.append("| Class | Precision | Recall | F1 |")
            lines.append("| --- | --- | --- | --- |")
            for m in per_class:
                lines.append(f"| {m['label']} | {_fmt(m['precision'])} | {_fmt(m['recall'])} | {_fmt(m['f1'])} |")
            lines.append("")

    # Extraction metrics
    lines.append("## Field Extraction Metrics\n")
    if result.extraction_metrics:
        ext = result.extraction_metrics.to_dict()
        per_field = ext.get("per_field", [])
        if not per_field:
            lines.append("*No field extraction ground truth available.*\n")
        else:
            lines.append(f"**Samples with field GT:** {ext.get('total_samples', 0)}\n")
            lines.append("| Field | EM | NEM | Precision | Recall | F1 | Skipped |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for fm in per_field:
                lines.append(
                    f"| {fm['field_name']} | {_fmt(fm.get('exact_match'))} | "
                    f"{_fmt(fm.get('normalised_exact_match'))} | {_fmt(fm.get('precision'))} | "
                    f"{_fmt(fm.get('recall'))} | {_fmt(fm.get('f1'))} | {fm.get('skipped_count', 0)} |"
                )
            lines.append("")
    else:
        lines.append("*Not evaluated.*\n")

    # Bounding-box metrics
    lines.append("## Bounding-Box Metrics\n")
    bbox = result.bbox_metrics.to_dict()
    if bbox.get("skipped_count", 0) == bbox.get("sample_count", 0):
        lines.append("*No bounding-box ground truth available for this dataset.*\n")
    else:
        lines.append(f"| Metric | Value |")
        lines.append(f"| --- | --- |")
        lines.append(f"| IoU threshold | {bbox.get('iou_threshold')} |")
        lines.append(f"| Mean IoU | {_fmt(bbox.get('mean_iou'))} |")
        lines.append(f"| Precision | {_fmt(bbox.get('precision'))} |")
        lines.append(f"| Recall | {_fmt(bbox.get('recall'))} |")
        lines.append(f"| F1 | {_fmt(bbox.get('f1'))} |")
        lines.append("")

    # Warnings
    if result.warnings:
        lines.append("## Warnings\n")
        for w in result.warnings:
            lines.append(f"- {w}")
        lines.append("")

    # Footer
    lines.append("---")
    lines.append("> **Note:** Risk scores in Doxis are review-priority heuristics, not fraud probabilities. "
                 "Public dataset evaluation does not infer fraud labels.")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Write all formats to disk
# ---------------------------------------------------------------------------

def write_reports(result: DatasetEvaluationResult, output_dir: Path) -> dict[str, Path]:
    """Write JSON, CSV, and Markdown reports to output_dir.

    Returns a dict of {format: path}.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    base = f"eval_{result.dataset_name}_{stamp}"

    paths: dict[str, Path] = {}

    json_path = output_dir / f"{base}.json"
    json_path.write_text(to_json(result), encoding="utf-8")
    paths["json"] = json_path

    csv_path = output_dir / f"{base}.csv"
    csv_path.write_text(to_csv(result), encoding="utf-8")
    paths["csv"] = csv_path

    md_path = output_dir / f"{base}.md"
    md_path.write_text(to_markdown(result), encoding="utf-8")
    paths["markdown"] = md_path

    return paths
