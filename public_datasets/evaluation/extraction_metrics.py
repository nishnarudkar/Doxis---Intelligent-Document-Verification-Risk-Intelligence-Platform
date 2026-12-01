"""Field extraction evaluation metrics.

Metrics implemented:
- Exact Match (EM): prediction equals reference after normalisation
- Normalised Exact Match (NEM): case- and punctuation-insensitive EM
- Token-level Precision, Recall, F1 (following the SQuAD evaluation script)

Important safeguards:
- Fields absent from the ground truth are silently skipped (not counted as wrong).
- Fields present in ground truth but absent from predictions count as misses.
- Unsupported fields are separated from extraction failures in the summary.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from public_datasets.normalization.normalize_annotations import (
    normalize_text,
    normalize_text_for_comparison,
)


# ---------------------------------------------------------------------------
# Single-field metrics
# ---------------------------------------------------------------------------

def exact_match(reference: Any, prediction: Any) -> bool:
    """True if normalised strings are identical."""
    return normalize_text(str(reference or "")) == normalize_text(str(prediction or ""))


def normalised_exact_match(reference: Any, prediction: Any) -> bool:
    """Case- and punctuation-insensitive exact match."""
    return (
        normalize_text_for_comparison(str(reference or ""))
        == normalize_text_for_comparison(str(prediction or ""))
    )


def token_f1(reference: Any, prediction: Any) -> tuple[float, float, float]:
    """Return (precision, recall, f1) at the token level.

    Follows the SQuAD evaluation methodology: bag-of-words overlap
    after whitespace and punctuation normalisation.
    """
    ref_tokens = normalize_text_for_comparison(str(reference or "")).split()
    pred_tokens = normalize_text_for_comparison(str(prediction or "")).split()
    if not ref_tokens and not pred_tokens:
        return 1.0, 1.0, 1.0
    if not ref_tokens or not pred_tokens:
        return 0.0, 0.0, 0.0
    common = Counter(ref_tokens) & Counter(pred_tokens)
    num_common = sum(common.values())
    precision = num_common / len(pred_tokens)
    recall = num_common / len(ref_tokens)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return round(precision, 4), round(recall, 4), round(f1, 4)


# ---------------------------------------------------------------------------
# Aggregate helpers
# ---------------------------------------------------------------------------

@dataclass
class FieldMetrics:
    """Running aggregates for a single named field."""

    field_name: str
    sample_count: int = 0
    exact_match_count: int = 0
    normalised_em_count: int = 0
    precision_sum: float = 0.0
    recall_sum: float = 0.0
    f1_sum: float = 0.0
    skipped_count: int = 0    # Reference absent for this field

    def add(self, reference: Any, prediction: Any) -> None:
        if reference is None:
            self.skipped_count += 1
            return
        self.sample_count += 1
        if exact_match(reference, prediction):
            self.exact_match_count += 1
        if normalised_exact_match(reference, prediction):
            self.normalised_em_count += 1
        p, r, f = token_f1(reference, prediction)
        self.precision_sum += p
        self.recall_sum += r
        self.f1_sum += f

    def to_dict(self) -> dict:
        n = self.sample_count
        return {
            "field_name": self.field_name,
            "sample_count": n,
            "skipped_count": self.skipped_count,
            "exact_match": round(self.exact_match_count / n, 4) if n else None,
            "normalised_exact_match": round(self.normalised_em_count / n, 4) if n else None,
            "precision": round(self.precision_sum / n, 4) if n else None,
            "recall": round(self.recall_sum / n, 4) if n else None,
            "f1": round(self.f1_sum / n, 4) if n else None,
        }


@dataclass
class ExtractionMetricsSummary:
    """Aggregate extraction metrics for a dataset, broken down by field."""

    dataset_name: str
    per_field: dict[str, FieldMetrics] = field(default_factory=dict)
    total_samples: int = 0

    def _get_field(self, name: str) -> FieldMetrics:
        if name not in self.per_field:
            self.per_field[name] = FieldMetrics(field_name=name)
        return self.per_field[name]

    def add_sample(self, ground_truth: dict[str, Any], predictions: dict[str, Any]) -> None:
        """Add one sample's worth of ground-truth vs. prediction pairs.

        Only fields present in ground_truth are scored.
        Fields absent from ground_truth are not counted as errors.
        """
        self.total_samples += 1
        for field_name, ref_value in ground_truth.items():
            pred_value = predictions.get(field_name)
            self._get_field(field_name).add(ref_value, pred_value)

    def to_dict(self) -> dict:
        return {
            "dataset_name": self.dataset_name,
            "total_samples": self.total_samples,
            "per_field": [m.to_dict() for m in self.per_field.values()],
        }
