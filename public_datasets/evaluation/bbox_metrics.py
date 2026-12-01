"""Bounding-box evaluation metrics: IoU, detection precision/recall.

All bounding boxes are assumed to be in the same coordinate space
(pixel coordinates, same page/image, x1<=x2, y1<=y2).

Metrics:
- Intersection over Union (IoU) for a single box pair
- Mean IoU over a set of matches
- Detection precision and recall at a configurable IoU threshold
  (using greedy matching, not Hungarian assignment)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple


class Box(NamedTuple):
    x1: float
    y1: float
    x2: float
    y2: float


def iou(box_a: Box, box_b: Box) -> float:
    """Compute Intersection over Union for two axis-aligned bounding boxes."""
    inter_x1 = max(box_a.x1, box_b.x1)
    inter_y1 = max(box_a.y1, box_b.y1)
    inter_x2 = min(box_a.x2, box_b.x2)
    inter_y2 = min(box_a.y2, box_b.y2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    area_a = max(0.0, box_a.x2 - box_a.x1) * max(0.0, box_a.y2 - box_a.y1)
    area_b = max(0.0, box_b.x2 - box_b.x1) * max(0.0, box_b.y2 - box_b.y1)
    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0
    return intersection / union


def _box_from_dict(d: dict) -> Box | None:
    """Convert a dict with x1/y1/x2/y2 keys to a Box."""
    try:
        return Box(float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"]))
    except (KeyError, TypeError, ValueError):
        return None


def detection_metrics(
    ground_truth_boxes: list[Box],
    predicted_boxes: list[Box],
    iou_threshold: float = 0.5,
) -> dict[str, float | int | None]:
    """Compute detection precision and recall at the given IoU threshold.

    Uses greedy one-to-one matching in order of decreasing IoU.

    Returns:
        tp: true positives
        fp: false positives
        fn: false negatives
        precision: tp / (tp + fp)
        recall: tp / (tp + fn)
        f1: harmonic mean of precision and recall
    """
    if not ground_truth_boxes and not predicted_boxes:
        return {"tp": 0, "fp": 0, "fn": 0, "precision": None, "recall": None, "f1": None}

    # Best pairs first, so an early box cannot steal a later box's better match.
    pairs = sorted(((score, g, p) for g, gt in enumerate(ground_truth_boxes)
                    for p, pred in enumerate(predicted_boxes)
                    if (score := iou(gt, pred)) >= iou_threshold and score > 0),
                   key=lambda item: (-item[0], item[1], item[2]))
    matched_gt: set[int] = set()
    matched_preds: set[int] = set()
    for _, g, p in pairs:
        if g not in matched_gt and p not in matched_preds:
            matched_gt.add(g)
            matched_preds.add(p)
    tp = len(matched_gt)
    fn = len(ground_truth_boxes) - tp
    fp = len(predicted_boxes) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


@dataclass
class BBoxMetricsSummary:
    """Running aggregate bounding-box metrics.

    ``mean_iou`` is the mean, over ground-truth boxes, of the best IoU with any prediction.
    """

    iou_threshold: float = 0.5
    iou_values: list[float] = field(default_factory=list)
    tp_total: int = 0
    fp_total: int = 0
    fn_total: int = 0
    sample_count: int = 0
    skipped_count: int = 0    # Samples with no ground-truth boxes

    def add_sample(
        self,
        gt_boxes: list[Box],
        pred_boxes: list[Box],
    ) -> None:
        self.sample_count += 1
        if not gt_boxes:
            self.skipped_count += 1
            return
        result = detection_metrics(gt_boxes, pred_boxes, self.iou_threshold)
        self.tp_total += result["tp"]
        self.fp_total += result["fp"]
        self.fn_total += result["fn"]
        # Also record per-matched-pair IoU
        for gt_box in gt_boxes:
            best = max((iou(gt_box, p) for p in pred_boxes), default=0.0)
            self.iou_values.append(best)

    @property
    def mean_iou(self) -> float | None:
        return round(sum(self.iou_values) / len(self.iou_values), 4) if self.iou_values else None

    @property
    def precision(self) -> float | None:
        denom = self.tp_total + self.fp_total
        return round(self.tp_total / denom, 4) if denom > 0 else None

    @property
    def recall(self) -> float | None:
        denom = self.tp_total + self.fn_total
        return round(self.tp_total / denom, 4) if denom > 0 else None

    def to_dict(self) -> dict:
        p = self.precision
        r = self.recall
        denom = 2 * self.tp_total + self.fp_total + self.fn_total
        f1 = round(2 * self.tp_total / denom, 4) if denom else None
        return {
            "iou_threshold": self.iou_threshold,
            "sample_count": self.sample_count,
            "skipped_count": self.skipped_count,
            "mean_iou": self.mean_iou,
            "tp": self.tp_total,
            "fp": self.fp_total,
            "fn": self.fn_total,
            "precision": p,
            "recall": r,
            "f1": f1,
        }
