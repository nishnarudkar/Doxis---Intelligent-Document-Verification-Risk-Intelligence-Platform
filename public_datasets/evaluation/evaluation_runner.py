"""Evaluation runner: connects dataset samples to Doxis predictions and metrics.

The runner operates in two modes:

1. Mock mode (default, no Ollama required):
   Predictions are empty dicts. This lets you verify the pipeline and
   compute coverage without running any ML models.

2. Live mode (requires PaddleOCR/Tesseract and optionally Ollama):
   The runner calls the existing Doxis document intelligence pipeline
   for each sample image that exists locally.

Evaluation is always reproducible: seeds, config, and engine versions
are recorded in the output.

Design rules:
- Samples without ground-truth labels for a metric are skipped, not penalised.
- Public dataset evaluation never infers fraud labels.
- Ollama is not required; use_llm=False is the default for dataset eval.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from public_datasets.normalization.schema import NormalizedSample
from public_datasets.evaluation.ocr_metrics import OCRMetricsSummary
from public_datasets.evaluation.extraction_metrics import ExtractionMetricsSummary
from public_datasets.evaluation.classification_metrics import ClassificationMetricsSummary
from public_datasets.evaluation.bbox_metrics import BBoxMetricsSummary, Box

logger = logging.getLogger(__name__)

# Type alias for a prediction function
PredictFn = Callable[[NormalizedSample], dict[str, Any]]


def _mock_predict(sample: NormalizedSample) -> dict[str, Any]:
    """Return empty predictions (baseline / pipeline-test mode)."""
    return {
        "ocr_text": None,
        "extracted_fields": {},
        "classification_label": None,
        "bounding_boxes": [],
    }


def _doxis_predict(sample: NormalizedSample, dataset_root: Path,
                   use_llm: bool = False) -> dict[str, Any]:
    """Call the Doxis document intelligence pipeline on the sample image."""
    if not sample.source_image_path:
        return _mock_predict(sample)
    img_path = dataset_root / sample.source_image_path
    if not img_path.exists():
        logger.debug("Image not found: %s", img_path)
        return _mock_predict(sample)

    try:
        from modules.document_intelligence.pipeline import run_document_intelligence
        content = img_path.read_bytes()
        _, extraction = run_document_intelligence(
            content, img_path.name, use_llm=use_llm, use_paddle=False
        )
        ocr_text = extraction.raw_text
        fields = {k: v.value for k, v in extraction.extracted_fields.items()}
        predicted_class = extraction.document_type.value if extraction.document_type else None
        return {
            "ocr_text": ocr_text,
            "extracted_fields": fields,
            "classification_label": predicted_class,
            "bounding_boxes": [],
        }
    except Exception as exc:
        logger.warning("Doxis pipeline failed for %s: %s", sample.sample_id, exc)
        return _mock_predict(sample)


@dataclass
class DatasetEvaluationResult:
    """Aggregated evaluation results for one dataset."""

    dataset_name: str
    total_samples: int = 0
    evaluated_samples: int = 0
    skipped_samples: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    ocr_metrics: OCRMetricsSummary = field(default_factory=OCRMetricsSummary)
    extraction_metrics: ExtractionMetricsSummary | None = None
    classification_metrics: ClassificationMetricsSummary = field(default_factory=ClassificationMetricsSummary)
    bbox_metrics: BBoxMetricsSummary = field(default_factory=BBoxMetricsSummary)
    config: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "dataset_name": self.dataset_name,
            "total_samples": self.total_samples,
            "evaluated_samples": self.evaluated_samples,
            "skipped_samples": self.skipped_samples,
            "skip_reasons": self.skip_reasons,
            "ocr_metrics": self.ocr_metrics.to_dict(),
            "extraction_metrics": self.extraction_metrics.to_dict() if self.extraction_metrics else None,
            "classification_metrics": self.classification_metrics.to_dict(),
            "bbox_metrics": self.bbox_metrics.to_dict(),
            "config": self.config,
            "warnings": self.warnings,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
        }
        return result


def evaluate_dataset(
    samples: list[NormalizedSample],
    dataset_root: Path | None = None,
    predict_fn: PredictFn | None = None,
    use_doxis_pipeline: bool = False,
    use_llm: bool = False,
    iou_threshold: float = 0.5,
    random_seed: int = 42,
) -> DatasetEvaluationResult:
    """Evaluate a list of NormalizedSamples and return aggregated metrics.

    Parameters
    ----------
    samples:
        Output of a dataset adapter's ``load_samples()``.
    dataset_root:
        Path to the downloaded dataset root (needed for live Doxis evaluation).
    predict_fn:
        Custom prediction function ``(sample) -> dict``. If None and
        ``use_doxis_pipeline=False``, mock predictions are used.
    use_doxis_pipeline:
        If True, call the Doxis OCR + extraction pipeline for each sample.
    use_llm:
        If True, also run the Ollama LLM extraction step (requires local Ollama).
    iou_threshold:
        IoU threshold for bounding-box detection metrics (default 0.5).
    random_seed:
        Recorded in the config for reproducibility; not used for shuffling.
    """
    if not samples:
        return DatasetEvaluationResult(dataset_name="unknown", warnings=["No samples provided."])

    dataset_name = samples[0].dataset_name
    start_time = time.monotonic()

    result = DatasetEvaluationResult(
        dataset_name=dataset_name,
        extraction_metrics=ExtractionMetricsSummary(dataset_name=dataset_name),
        bbox_metrics=BBoxMetricsSummary(iou_threshold=iou_threshold),
        config={
            "use_doxis_pipeline": use_doxis_pipeline,
            "use_llm": use_llm,
            "iou_threshold": iou_threshold,
            "random_seed": random_seed,
            "sample_count": len(samples),
        },
    )

    if predict_fn is None:
        if use_doxis_pipeline and dataset_root:
            predict_fn = lambda s: _doxis_predict(s, dataset_root, use_llm=use_llm)
        else:
            predict_fn = _mock_predict

    for sample in samples:
        result.total_samples += 1
        try:
            prediction = predict_fn(sample)
        except Exception as exc:
            logger.warning("predict_fn failed for %s: %s", sample.sample_id, exc)
            result.skipped_samples += 1
            result.skip_reasons.setdefault("predict_fn_error", 0)
            result.skip_reasons["predict_fn_error"] += 1
            continue

        result.evaluated_samples += 1

        # OCR metrics
        if sample.has_ocr_ground_truth():
            result.ocr_metrics.add(sample.ocr_ground_truth, prediction.get("ocr_text"))
        else:
            result.ocr_metrics.skipped_count += 1
            result.ocr_metrics.sample_count += 1

        # Field extraction metrics
        if sample.has_field_ground_truth():
            result.extraction_metrics.add_sample(
                sample.normalized_fields,
                prediction.get("extracted_fields", {}),
            )

        # Classification metrics
        result.classification_metrics.add(
            sample.classification_label,
            prediction.get("classification_label"),
        )

        # Bounding-box metrics
        gt_boxes = [
            Box(b.x1, b.y1, b.x2, b.y2)
            for b in sample.bounding_boxes
        ]
        pred_box_dicts = prediction.get("bounding_boxes", [])
        pred_boxes = []
        for b in pred_box_dicts:
            if isinstance(b, dict):
                try:
                    pred_boxes.append(Box(b["x1"], b["y1"], b["x2"], b["y2"]))
                except (KeyError, TypeError, ValueError):
                    continue
        result.bbox_metrics.add_sample(gt_boxes, pred_boxes)

    result.elapsed_seconds = time.monotonic() - start_time
    return result
