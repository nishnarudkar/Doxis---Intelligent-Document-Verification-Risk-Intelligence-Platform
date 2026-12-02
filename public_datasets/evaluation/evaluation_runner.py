"""Evaluation runner: feeds dataset samples to a predictor and accumulates metrics.

Design rules:
- A metric is computed only when the sample has ground truth for it AND the predictor
  produced that output. Otherwise it is listed under ``unsupported_metrics`` with the
  reason, and is never counted as an error.
- Samples that could not be processed (missing image, OCR/LLM outage) are skipped with
  a reason.
- Results are reported per dataset and per document type. Datasets are never combined.
- Fraud labels are never inferred from public datasets.
- No model is required: the default predictor predicts nothing.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from public_datasets.evaluation.bbox_metrics import BBoxMetricsSummary, Box
from public_datasets.evaluation.classification_metrics import ClassificationMetricsSummary
from public_datasets.evaluation.extraction_metrics import ExtractionMetricsSummary
from public_datasets.evaluation.ocr_metrics import OCRMetricsSummary, reading_order_text
from public_datasets.evaluation.predictors import (
    DoxisPredictor, SampleSkipped, environment_versions, mock_predict,
)
from public_datasets.normalization.normalize_annotations import normalize_text_for_comparison
from public_datasets.normalization.schema import NormalizedSample

logger = logging.getLogger(__name__)

PredictFn = Callable[[NormalizedSample], dict[str, Any]]

_NO_GT = "dataset provides no ground truth for this metric"
_NO_PRED = "the selected predictor does not produce this output"
_MAX_WARNINGS = 20


def _doxis_class(label: str | None) -> str | None:
    """The keyword classifier says "general" where annotations say "other"."""
    return "other" if label == "general" else label


def _comparison_texts(sample: NormalizedSample, prediction: dict[str, Any]) -> tuple[str, str, bool]:
    """(reference, hypothesis, reordered). Reorders only if both sides have every box."""
    reference, hypothesis = sample.reference_text(), prediction["ocr_text"]
    blocks = prediction.get("text_blocks") or []
    if sample.text_blocks and blocks and all(b.bbox for b in sample.text_blocks) \
            and all(b.get("bbox") for b in blocks):
        ref = [(b.text, b.bbox.x1, b.bbox.y1, b.bbox.x2, b.bbox.y2) for b in sample.text_blocks]
        hyp = [(b["text"], *(b["bbox"][k] for k in ("x1", "y1", "x2", "y2"))) for b in blocks]
        return reading_order_text(ref), reading_order_text(hyp), True
    return reference, hypothesis, False


@dataclass
class MetricGroup:
    """All metric accumulators for one population of samples."""

    name: str
    iou_threshold: float = 0.5
    ignore_case: bool = False
    samples: int = 0
    ocr: OCRMetricsSummary = field(default_factory=OCRMetricsSummary)
    extraction: ExtractionMetricsSummary | None = None
    classification: ClassificationMetricsSummary = field(default_factory=ClassificationMetricsSummary)
    bbox: BBoxMetricsSummary = field(default_factory=BBoxMetricsSummary)
    reordered: int = 0
    scope: Counter = field(default_factory=Counter)
    value_targets: int = 0
    values_found: int = 0
    #: unsupported[metric][reason] = number of samples
    unsupported: dict[str, Counter] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.ocr.ignore_case = self.ignore_case
        self.bbox.iou_threshold = self.iou_threshold
        self.extraction = ExtractionMetricsSummary(dataset_name=self.name)

    def _unsupported(self, reason: str, *metrics: str) -> None:
        for metric in metrics:
            self.unsupported.setdefault(metric, Counter())[reason] += 1

    def add(self, sample: NormalizedSample, pred: dict[str, Any], aliases: dict[str, list[str]]) -> None:
        self.samples += 1

        # OCR
        if not sample.has_ocr_ground_truth():
            self.ocr.add(None, None)
            self._unsupported(_NO_GT, "ocr_cer", "ocr_wer")
        elif pred.get("ocr_text") is None:
            self._unsupported(_NO_PRED, "ocr_cer", "ocr_wer")
        else:
            unsegmented = sample.metadata.get("language") in {"zh", "ja", "th"}
            reference, hypothesis, reordered = _comparison_texts(sample, pred)
            self.reordered += reordered
            self.ocr.add(reference, hypothesis, score_words=not unsegmented)
            if unsegmented:
                self._unsupported("language is written without spaces between words", "ocr_wer")

        targets = sample.metadata.get("ocr_value_targets") or []
        if targets and pred.get("ocr_text") is None:
            self._unsupported(_NO_PRED, "ocr_value_recall")
        elif targets:
            text = normalize_text_for_comparison(pred["ocr_text"])
            self.value_targets += len(targets)
            self.values_found += sum(
                bool(t := normalize_text_for_comparison(v)) and f" {t} " in f" {text} " for v in targets)

        # Field extraction
        if not sample.has_field_ground_truth():
            self._unsupported(_NO_GT, "field_extraction")
        else:
            if sample.metadata.get("open_vocabulary_fields"):
                self.extraction.open_vocabulary = True
            self.extraction.add_sample(sample.normalized_fields, pred.get("extracted_fields"), aliases,
                                       grouping_only=bool(sample.metadata.get("grouping_only_amounts")))
            if pred.get("extracted_fields") is None:
                self._unsupported(_NO_PRED, "field_extraction")

        # Classification
        truth = _doxis_class(sample.doxis_label())
        if sample.metadata.get("document_scope"):
            # Generic forms are outside the six Doxis types: report how they are scoped instead.
            self._unsupported("documents are outside the supported document types", "classification")
            if pred.get("document_scope"):
                self.scope[pred["document_scope"]] += 1
        elif truth is None:
            self.classification.add(None, None)
            self._unsupported(_NO_GT, "classification")
        elif pred.get("classification_label") is None:
            self.classification.unsupported_count += 1
            self._unsupported(_NO_PRED, "classification")
        else:
            self.classification.add(truth, _doxis_class(pred["classification_label"]))

        # Bounding boxes
        levels = sample.metadata.get("bbox_level"), pred.get("bbox_level")
        if not sample.bounding_boxes:
            self.bbox.add_sample([], [])
            self._unsupported(_NO_GT, "bbox")
        elif pred.get("bounding_boxes") is None:
            self._unsupported(_NO_PRED, "bbox")
        elif all(levels) and levels[0] != levels[1]:
            self._unsupported(f"annotations are {levels[0]}-level but predictions are {levels[1]}-level", "bbox")
        else:
            boxes = []
            for b in pred["bounding_boxes"]:
                try:
                    boxes.append(Box(*(float(b[k]) for k in ("x1", "y1", "x2", "y2"))))
                except (KeyError, TypeError, ValueError):
                    logger.warning("[%s] Ignoring malformed predicted box %r", sample.sample_id, b)
            self.bbox.add_sample([Box(b.x1, b.y1, b.x2, b.y2) for b in sample.bounding_boxes], boxes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluated_samples": self.samples,
            "ocr_metrics": {
                **self.ocr.to_dict(),
                "reading_order_normalised_samples": self.reordered,
                "value_targets": self.value_targets,
                "value_recall": round(self.values_found / self.value_targets, 4) if self.value_targets else None,
            },
            "document_scope": dict(sorted(self.scope.items())),
            "extraction_metrics": self.extraction.to_dict(),
            "classification_metrics": self.classification.to_dict(),
            "bbox_metrics": self.bbox.to_dict(),
            "unsupported_metrics": {m: dict(sorted(r.items())) for m, r in sorted(self.unsupported.items())},
        }


@dataclass
class DatasetEvaluationResult:
    """Aggregated evaluation results for one dataset."""

    dataset_name: str
    total_samples: int = 0
    evaluated_samples: int = 0
    skipped_samples: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    overall: MetricGroup | None = None
    per_document_type: dict[str, MetricGroup] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, Any] = field(default_factory=dict)
    engines_used: dict[str, int] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    def __post_init__(self) -> None:
        self.overall = self.overall or MetricGroup(self.dataset_name)

    @property
    def ocr_metrics(self) -> OCRMetricsSummary:
        return self.overall.ocr

    @property
    def extraction_metrics(self) -> ExtractionMetricsSummary:
        return self.overall.extraction

    @property
    def classification_metrics(self) -> ClassificationMetricsSummary:
        return self.overall.classification

    @property
    def bbox_metrics(self) -> BBoxMetricsSummary:
        return self.overall.bbox

    def to_dict(self) -> dict[str, Any]:
        overall = self.overall.to_dict()
        return {
            "dataset_name": self.dataset_name,
            "total_samples": self.total_samples,
            **overall,
            "evaluated_samples": self.evaluated_samples,
            "skipped_samples": self.skipped_samples,
            "skip_reasons": dict(sorted(self.skip_reasons.items())),
            "per_document_type": {k: g.to_dict() for k, g in sorted(self.per_document_type.items())},
            "config": self.config,
            "versions": self.versions,
            "engines_used": self.engines_used,
            "provenance": self.provenance,
            "warnings": self.warnings,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
        }


def evaluate_dataset(
    samples: Iterable[NormalizedSample],
    dataset_root: Path | None = None,
    predict_fn: PredictFn | None = None,
    use_doxis_pipeline: bool = False,
    use_llm: bool = False,
    iou_threshold: float = 0.5,
    random_seed: int = 42,
    *,
    dataset_name: str | None = None,
    field_aliases: dict[str, list[str]] | None = None,
    ignore_case: bool = False,
    load_skips: dict[str, int] | None = None,
    provenance: dict[str, Any] | None = None,
    extra_config: dict[str, Any] | None = None,
) -> DatasetEvaluationResult:
    """Evaluate samples of ONE dataset and return aggregated metrics.

    ``predict_fn`` (see predictors.py) takes precedence; otherwise
    ``use_doxis_pipeline`` selects the real pipeline, and the default predicts nothing.
    ``load_skips`` are records the adapter could not read; they count as skipped.
    """
    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be in (0, 1]")
    start = time.monotonic()
    if predict_fn is None:
        if use_doxis_pipeline:
            if dataset_root is None:
                raise ValueError("use_doxis_pipeline needs dataset_root")
            predict_fn = DoxisPredictor(dataset_root, use_llm=use_llm)
        else:
            predict_fn = mock_predict

    result: DatasetEvaluationResult | None = None
    engines: Counter = Counter()
    skips: Counter = Counter(load_skips or {})
    warnings: Counter = Counter()
    ids = hashlib.sha256()
    count = 0

    def group(name: str) -> MetricGroup:
        return MetricGroup(name, iou_threshold, ignore_case)

    for sample in samples:
        if result is None:
            result = DatasetEvaluationResult(sample.dataset_name, overall=group(sample.dataset_name))
        elif sample.dataset_name != result.dataset_name:
            raise ValueError("evaluate_dataset scores one dataset at a time "
                             f"(got {result.dataset_name!r} and {sample.dataset_name!r})")
        count += 1
        ids.update(sample.sample_id.encode() + b"\n")
        try:
            prediction = predict_fn(sample)
        except SampleSkipped as exc:
            logger.warning("[%s] skipped: %s", sample.sample_id, exc)
            skips[exc.reason] += 1
            continue
        except Exception:
            logger.exception("[%s] predictor failed", sample.sample_id)
            skips["predict_fn_error"] += 1
            continue
        result.evaluated_samples += 1
        engines[prediction.get("engine") or "unspecified"] += 1
        warnings.update(prediction.get("warnings") or [])
        kind = sample.document_type or "unlabelled"
        typed = result.per_document_type.setdefault(kind, group(f"{result.dataset_name}/{kind}"))
        for target in (result.overall, typed):
            target.add(sample, prediction, field_aliases or {})

    if result is None:
        result = DatasetEvaluationResult(dataset_name or "unknown", overall=group(dataset_name or "unknown"),
                                         warnings=["No samples provided."])
    result.skip_reasons = dict(skips)
    result.skipped_samples = sum(skips.values())
    result.total_samples = count + sum((load_skips or {}).values())
    result.engines_used = dict(sorted(engines.items()))
    result.versions = environment_versions(use_llm)
    result.provenance = provenance or {}
    result.warnings += [f"{text} (x{n})" for text, n in warnings.most_common(_MAX_WARNINGS)]
    truths = [t for t, row in result.classification_metrics.confusion.items() if row]
    if len(truths) == 1:
        result.warnings.append(f"Every sample has the class {truths[0]!r} (assigned per dataset, not annotated per "
                               "document), so classification accuracy is only the recall of that class.")
    result.config = {
        "use_doxis_pipeline": use_doxis_pipeline,
        "use_llm": use_llm,
        "iou_threshold": iou_threshold,
        "ignore_case": ignore_case,
        "random_seed": random_seed,
        "sample_count": count,
        "sample_ids_sha256": ids.hexdigest(),
        "field_aliases": field_aliases or {},
        **(extra_config or {}),
    }
    result.elapsed_seconds = time.monotonic() - start
    return result
