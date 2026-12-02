"""Report generator: JSON (complete), CSV (flat metrics) and Markdown (readable).

Reports are reproducible: everything except ``generated_at`` and ``elapsed_seconds`` is
a function of the inputs, and ``content_sha256`` (computed without those two) is equal
for two runs that produced the same result.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

from public_datasets.evaluation.evaluation_runner import DatasetEvaluationResult

_VOLATILE = ("generated_at", "elapsed_seconds", "content_sha256")
DISCLAIMER = ("Risk scores in Doxis are review-priority heuristics, not fraud probabilities. "
              "QR, stamp or signature presence does not prove authenticity. "
              "Public dataset evaluation does not infer fraud labels.")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fmt(val: Any) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def _cell(val: Any) -> str:
    return _fmt(val).replace("|", "\\|").replace("\n", " ")


def _none(section: str, val: Any) -> Any:
    return val if val is not None else "not installed / not used" if section == "versions" else "none"


def _csv_safe(val: Any) -> str:
    """Field names come from datasets; stop spreadsheets from running them as formulas."""
    text = str(val)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def stamp(payload: dict[str, Any]) -> dict[str, Any]:
    """Add timestamp, disclaimer and reproducibility digest to a report payload."""
    payload = {**payload, "disclaimer": DISCLAIMER}
    stable = {k: v for k, v in payload.items() if k not in _VOLATILE}
    digest = hashlib.sha256(json.dumps(stable, sort_keys=True, ensure_ascii=False, default=str).encode())
    return {**payload, "generated_at": _now_iso(), "content_sha256": digest.hexdigest()}


def build_payload(result: DatasetEvaluationResult) -> dict[str, Any]:
    return stamp(result.to_dict())


def to_json(result: DatasetEvaluationResult, indent: int = 2) -> str:
    return json.dumps(build_payload(result), indent=indent, ensure_ascii=False)


def md_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(_cell(c) for c in row) + " |" for row in rows), ""]


def confusion_table(matrix: dict[str, dict[str, int]]) -> list[str]:
    columns = sorted({p for row in matrix.values() for p in row})
    return md_table(["true \\ predicted", *columns],
                    [[t, *(row.get(c, 0) for c in columns)] for t, row in sorted(matrix.items())])


def _metric_rows(group: dict[str, Any]) -> list[tuple[str, Any, str]]:
    """Flat (metric, value, note) rows; only metrics that were actually computed."""
    rows: list[tuple[str, Any, str]] = []
    ocr = group["ocr_metrics"]
    if ocr["evaluated_count"]:
        note = f"lower is better; n={ocr['evaluated_count']}"
        rows += [(k, ocr[k], note) for k in ("mean_cer", "mean_wer", "corpus_cer", "corpus_wer")
                 if ocr[k] is not None]
    if ocr["value_recall"] is not None:
        rows.append(("ocr_value_recall", ocr["value_recall"], f"annotated values={ocr['value_targets']}"))
    scope_total = sum(group["document_scope"].values())
    rows += [(f"scope_{k}_rate", v / scope_total, f"{v} of {scope_total} generic forms")
             for k, v in group["document_scope"].items()]
    cls = group["classification_metrics"]
    if cls["evaluated_count"]:
        rows.append(("classification_accuracy", cls["accuracy"], f"n={cls['evaluated_count']}"))
        rows += [(f"classification_macro_{k}", v, "") for k, v in cls["macro_averages"].items()]
    ext = group["extraction_metrics"]
    if ext["evaluated_samples"]:
        for fm in [ext["micro"], *ext["per_field"]]:
            rows += [(f"extraction_{fm['field_name']}_{k}", fm[k], f"n={fm['sample_count']}")
                     for k in ("exact_match", "normalised_exact_match", "precision", "recall", "f1",
                               "token_f1", "missing_count", "wrong_count")]
    box = group["bbox_metrics"]
    if box["sample_count"] > box["skipped_count"]:
        rows += [(f"bbox_{k}", box[k], f"IoU>={box['iou_threshold']}" if k != "mean_iou" else "")
                 for k in ("mean_iou", "precision", "recall", "f1")]
    return rows


def to_csv(result: DatasetEvaluationResult) -> str:
    """Flat CSV. ``scope`` is "all" or the document type the row refers to."""
    data = build_payload(result)
    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")

    def row(metric: str, value: Any, notes: str = "", scope: str = "all") -> None:
        writer.writerow([_csv_safe(metric), _fmt(value), notes, scope])

    writer.writerow(["metric", "value", "notes", "scope"])
    for key in ("generated_at", "content_sha256", "dataset_name", "total_samples", "evaluated_samples",
                "skipped_samples", "elapsed_seconds"):
        row(key, data[key])
    for reason, n in data["skip_reasons"].items():
        row(f"skipped_{reason}", n)
    scopes = {"all": data, **data["per_document_type"]}
    for scope, group in scopes.items():
        for metric, value, notes in _metric_rows(group):
            row(metric, value, notes, scope)
        for metric, reasons in group["unsupported_metrics"].items():
            for reason, n in reasons.items():
                row(f"unsupported_{metric}", n, reason, scope)
    return buf.getvalue()


def _group_sections(group: dict[str, Any], level: str) -> list[str]:
    lines: list[str] = []
    rows = [r for r in _metric_rows(group) if not r[0].startswith("extraction_")]
    if rows:
        lines += [f"{level} Metrics", "", *md_table(["Metric", "Value", "Notes"], [list(r) for r in rows])]

    cls = group["classification_metrics"]
    if cls["evaluated_count"]:
        lines += [f"{level} Classification by class", "",
                  *md_table(["Class", "Support", "Precision", "Recall", "F1"],
                            [[m["label"], m["support"], m["precision"], m["recall"], m["f1"]]
                             for m in cls["per_class"]]),
                  f"{level} Confusion matrix", "", *confusion_table(cls["confusion_matrix"])]

    ext = group["extraction_metrics"]
    if ext["evaluated_samples"]:
        lines += [f"{level} Field extraction", "", f"Samples scored: {ext['evaluated_samples']}. "
                  "Fields the dataset does not label are not scored.", ""]
        if ext["open_vocabulary"]:
            lines += [f"Field names are free text ({ext['distinct_field_names']} distinct), "
                      "so only pooled figures are shown.", ""]
        keys = ("sample_count", "missing_count", "wrong_count", "exact_match", "normalised_exact_match",
                "precision", "recall", "f1", "token_f1")
        lines += md_table(["Field", "N", "Missing", "Wrong", "EM", "NEM", "Precision", "Recall", "F1", "Token F1"],
                          [[m["field_name"], *(m[k] for k in keys)] for m in [*ext["per_field"], ext["micro"]]])
    if not rows and not ext["evaluated_samples"]:
        lines += ["*No metric could be computed for this group.*", ""]
    return lines


def to_markdown(result: DatasetEvaluationResult) -> str:
    """Generate a human-readable Markdown evaluation report."""
    data = build_payload(result)
    lines = [f"# Doxis Evaluation Report — {data['dataset_name']}", "",
             f"**Generated:** {data['generated_at']}  ", f"**Elapsed:** {data['elapsed_seconds']:.1f}s  ",
             f"**Content SHA-256:** `{data['content_sha256']}`", ""]
    predictor = data["config"].get("predictor")
    if predictor in ("none", "echo", "noisy"):
        lines += [f"> **MOCK RUN (`{predictor}`).** These numbers test the evaluation pipeline. "
                  "They say nothing about Doxis quality.", ""]
    elif predictor == "oracle-text":
        lines += ["> **ORACLE TEXT.** The classifier/extractor received ground-truth text instead of OCR "
                  "output, so results exclude OCR errors.", ""]

    lines += ["## Summary", "", *md_table(["Item", "Value"], [
        ["Total samples", data["total_samples"]], ["Evaluated", data["evaluated_samples"]],
        ["Skipped", data["skipped_samples"]],
        *([f"Skipped ({r})", n] for r, n in data["skip_reasons"].items())])]
    lines += _group_sections(data, "##")

    if data["unsupported_metrics"]:
        lines += ["## Unsupported metrics", "", "Not computed and not counted as errors.", "",
                  *md_table(["Metric", "Samples", "Reason"],
                            [[m, n, r] for m, reasons in data["unsupported_metrics"].items()
                             for r, n in reasons.items()])]
    if len(data["per_document_type"]) > 1:
        for kind, group in data["per_document_type"].items():
            lines += [f"## Document type: {kind}", "", f"Evaluated samples: {group['evaluated_samples']}", "",
                      *_group_sections(group, "###")]

    for title, key in (("Configuration", "config"), ("Versions", "versions"),
                       ("Engines used (samples)", "engines_used"), ("Dataset provenance", "provenance")):
        if data[key]:
            lines += [f"## {title}", "", *(f"- **{k}**: {_none(key, v)}" for k, v in data[key].items()), ""]
    if data["warnings"]:
        lines += ["## Warnings", "", *(f"- {_cell(w)}" for w in data["warnings"]), ""]
    lines += ["---", f"> **Note:** {DISCLAIMER}", ""]
    return "\n".join(lines)


def write_files(contents: dict[str, str], output_dir: Path, name: str) -> dict[str, Path]:
    """Write {extension: text}, never overwriting an earlier report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    base = f"eval_{name}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}"
    paths = {}
    for ext, text in contents.items():
        path = output_dir / f"{base}.{ext}"
        with path.open("x", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        paths["markdown" if ext == "md" else ext] = path
    return paths


def write_reports(result: DatasetEvaluationResult, output_dir: Path) -> dict[str, Path]:
    """Write JSON, CSV and Markdown reports; returns {format: path}."""
    return write_files({"json": to_json(result), "csv": to_csv(result), "md": to_markdown(result)},
                       Path(output_dir), result.dataset_name)
