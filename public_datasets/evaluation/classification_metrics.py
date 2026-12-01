"""Document classification evaluation metrics.

Metrics:
- Accuracy
- Per-class Precision, Recall, F1
- Macro-averaged Precision, Recall, F1
- Confusion matrix

No external dependencies (sklearn is not required). Pure Python implementation.

Important: metrics are computed only over samples that have a ground-truth
classification label. Samples without labels are counted as skipped.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ClassificationMetricsSummary:
    """Running confusion matrix and derived metrics."""

    # confusion[true_label][predicted_label] = count
    confusion: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))
    total_samples: int = 0
    evaluated_count: int = 0
    skipped_count: int = 0    # No ground-truth label
    unsupported_count: int = 0  # Label exists but no classifier ran

    def add(self, true_label: str | None, predicted_label: str | None) -> None:
        self.total_samples += 1
        if true_label is None:
            self.skipped_count += 1
            return
        self.evaluated_count += 1
        pred = predicted_label if predicted_label is not None else "__no_prediction__"
        self.confusion[true_label][pred] += 1

    @property
    def all_labels(self) -> list[str]:
        labels: set[str] = set(self.confusion.keys())
        for preds in self.confusion.values():
            labels.update(preds.keys())
        labels.discard("__no_prediction__")
        return sorted(labels)

    @property
    def accuracy(self) -> float | None:
        if self.evaluated_count == 0:
            return None
        correct = sum(
            self.confusion[label].get(label, 0)
            for label in self.confusion
        )
        return round(correct / self.evaluated_count, 4)

    def per_class_metrics(self) -> list[dict[str, Any]]:
        result = []
        labels = self.all_labels
        for label in labels:
            row = self.confusion.get(label, {})
            tp = row.get(label, 0)
            fp = sum(preds.get(label, 0) for other, preds in self.confusion.items() if other != label)
            fn = sum(row.values()) - tp  # includes __no_prediction__
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            result.append({
                "label": label,
                "support": tp + fn,
                "tp": tp, "fp": fp, "fn": fn,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            })
        return result

    def macro_averages(self) -> dict[str, float | None]:
        # Average over classes that occur in the ground truth.
        per_class = [m for m in self.per_class_metrics() if m["support"]]
        if not per_class:
            return {"precision": None, "recall": None, "f1": None}
        n = len(per_class)
        return {
            "precision": round(sum(m["precision"] for m in per_class) / n, 4),
            "recall": round(sum(m["recall"] for m in per_class) / n, 4),
            "f1": round(sum(m["f1"] for m in per_class) / n, 4),
        }

    def confusion_matrix_dict(self) -> dict[str, dict[str, int]]:
        """Return confusion matrix as a plain dict (JSON-serialisable)."""
        return {k: dict(sorted(v.items())) for k, v in sorted(self.confusion.items()) if v}

    def to_dict(self) -> dict:
        return {
            "total_samples": self.total_samples,
            "evaluated_count": self.evaluated_count,
            "skipped_count": self.skipped_count,
            "unsupported_count": self.unsupported_count,
            "accuracy": self.accuracy,
            "macro_averages": self.macro_averages(),
            "per_class": self.per_class_metrics(),
            "confusion_matrix": self.confusion_matrix_dict(),
        }
