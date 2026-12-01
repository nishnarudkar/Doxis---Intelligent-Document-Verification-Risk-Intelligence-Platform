"""Field extraction evaluation metrics.

- Exact Match (EM): equal after whitespace normalisation.
- Normalised Exact Match (NEM): equal as dates / amounts / punctuation-free text.
- Field-level Precision, Recall, F1: a prediction is correct when NEM holds.
    TP = correct, FP = wrong value, FN = wrong or missing value.
- Token F1 (SQuAD bag-of-words overlap).

Safeguards:
- Fields absent from the ground truth are never scored, not even as false positives:
  we cannot know whether a value the dataset did not label is wrong.
- Missing predictions are counted separately from wrong ones.
- Whether an extractor ran at all is decided by the runner; if it did not, the fields
  are reported as unsupported instead of as failures.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from public_datasets.normalization.normalize_annotations import (
    canonical_value,
    field_key,
    normalize_text,
    normalize_text_for_comparison,
)


# ---------------------------------------------------------------------------
# Single-field metrics
# ---------------------------------------------------------------------------

def _text(value: Any) -> str:
    return normalize_text("" if value is None else str(value))


def exact_match(reference: Any, prediction: Any) -> bool:
    """True if normalised strings are identical."""
    return _text(reference) == _text(prediction)


def normalised_exact_match(reference: Any, prediction: Any) -> bool:
    """Case- and punctuation-insensitive exact match."""
    return normalize_text_for_comparison(_text(reference)) == normalize_text_for_comparison(_text(prediction))


def token_f1(reference: Any, prediction: Any) -> tuple[float, float, float]:
    """Return (precision, recall, f1) at the token level.

    Follows the SQuAD evaluation methodology: bag-of-words overlap
    after whitespace and punctuation normalisation.
    """
    ref_tokens = normalize_text_for_comparison(_text(reference)).split()
    pred_tokens = normalize_text_for_comparison(_text(prediction)).split()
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

def precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    """Standard P/R/F1; None (not 0) when the denominator is empty."""
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return {k: None if v is None else round(v, 4)
            for k, v in (("precision", precision), ("recall", recall), ("f1", f1))}


@dataclass
class FieldMetrics:
    """Running aggregates for a single named field (or for all fields pooled)."""

    field_name: str
    sample_count: int = 0
    exact_match_count: int = 0
    normalised_em_count: int = 0
    missing_count: int = 0    # No value predicted
    wrong_count: int = 0      # A value was predicted, but not the right one
    token_f1_sum: float = 0.0
    skipped_count: int = 0    # Reference absent for this field

    def add(self, reference: Any, prediction: Any, *, grouping_only: bool = False) -> None:
        if not _text(reference):
            self.skipped_count += 1
            return
        self.sample_count += 1
        if not _text(prediction):
            self.missing_count += 1
            return
        if exact_match(reference, prediction):
            self.exact_match_count += 1
        a, b = (canonical_value(self.field_name, v, grouping_only=grouping_only)
                for v in (reference, prediction))
        if a == b:
            self.normalised_em_count += 1
        else:
            self.wrong_count += 1
        self.token_f1_sum += token_f1(reference, prediction)[2]

    def merge(self, other: "FieldMetrics") -> None:
        for name in ("sample_count", "exact_match_count", "normalised_em_count", "missing_count",
                     "wrong_count", "token_f1_sum", "skipped_count"):
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def to_dict(self) -> dict:
        n = self.sample_count
        return {
            "field_name": self.field_name,
            "sample_count": n,
            "skipped_count": self.skipped_count,
            "missing_count": self.missing_count,
            "wrong_count": self.wrong_count,
            "exact_match": round(self.exact_match_count / n, 4) if n else None,
            "normalised_exact_match": round(self.normalised_em_count / n, 4) if n else None,
            **precision_recall_f1(self.normalised_em_count, self.wrong_count,
                                  self.wrong_count + self.missing_count),
            "token_f1": round(self.token_f1_sum / n, 4) if n else None,
        }


@dataclass
class ExtractionMetricsSummary:
    """Aggregate extraction metrics for a dataset, broken down by field."""

    dataset_name: str
    per_field: dict[str, FieldMetrics] = field(default_factory=dict)
    total_samples: int = 0       # Samples with field ground truth
    evaluated_samples: int = 0   # ... for which an extractor actually ran
    open_vocabulary: bool = False  # Field names are free text (FUNSD questions)

    def _get_field(self, name: str) -> FieldMetrics:
        return self.per_field.setdefault(name, FieldMetrics(field_name=name))

    def add_sample(self, ground_truth: dict[str, Any], predictions: dict[str, Any] | None,
                   aliases: dict[str, list[str]] | None = None, *, grouping_only: bool = False) -> None:
        """Score one sample. ``predictions=None`` means extraction was unsupported.

        Names are compared as snake_case keys. ``aliases`` maps a ground-truth field
        to other names the extractor may use for it, in order of preference.
        """
        self.total_samples += 1
        if predictions is None:
            return
        self.evaluated_samples += 1
        by_key = {field_key(k): v for k, v in predictions.items()}
        for name, reference in ground_truth.items():
            candidates = [name, *(aliases or {}).get(name, [])]
            value = next((by_key[field_key(c)] for c in candidates if _text(by_key.get(field_key(c)))), None)
            self._get_field(name).add(reference, value, grouping_only=grouping_only)

    def overall(self) -> FieldMetrics:
        total = FieldMetrics(field_name="__all_fields__")
        for metrics in self.per_field.values():
            total.merge(metrics)
        return total

    def to_dict(self) -> dict:
        return {
            "dataset_name": self.dataset_name,
            "total_samples": self.total_samples,
            "evaluated_samples": self.evaluated_samples,
            "open_vocabulary": self.open_vocabulary,
            "distinct_field_names": len(self.per_field),
            "micro": self.overall().to_dict(),
            # Thousands of one-off names carry no information; report pooled only.
            "per_field": [] if self.open_vocabulary
            else [m.to_dict() for _, m in sorted(self.per_field.items())],
        }
