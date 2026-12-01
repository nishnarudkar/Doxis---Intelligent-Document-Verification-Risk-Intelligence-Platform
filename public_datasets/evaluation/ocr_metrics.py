"""OCR evaluation metrics: Character Error Rate and Word Error Rate.

Both metrics use the standard edit-distance formulation.
Whitespace is normalised before comparison to avoid penalising formatting
differences that are irrelevant to OCR quality.

Reference:
  Mohri, M., Pereira, F., Riley, M. (2002). Weighted finite-state transducers
  in speech recognition. Computer Speech & Language.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from public_datasets.normalization.normalize_annotations import normalize_text


# ---------------------------------------------------------------------------
# Edit distance (Levenshtein)
# ---------------------------------------------------------------------------

def _edit_distance(a: Sequence, b: Sequence) -> int:
    """Standard dynamic-programming Levenshtein distance."""
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    # Use two rows to save memory
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, [0] * (n + 1)
    return prev[n]


# ---------------------------------------------------------------------------
# CER
# ---------------------------------------------------------------------------

def character_error_rate(reference: str | None, hypothesis: str | None) -> float | None:
    """Compute CER = edit_distance(ref_chars, hyp_chars) / len(ref_chars).

    Returns None when the reference is empty or unavailable.
    A CER > 1.0 is possible when the hypothesis is much longer than the reference.
    """
    ref = normalize_text(reference or "")
    hyp = normalize_text(hypothesis or "")
    if not ref:
        return None
    dist = _edit_distance(list(ref), list(hyp))
    return dist / len(ref)


# ---------------------------------------------------------------------------
# WER
# ---------------------------------------------------------------------------

def word_error_rate(reference: str | None, hypothesis: str | None) -> float | None:
    """Compute WER = edit_distance(ref_words, hyp_words) / len(ref_words).

    Returns None when the reference is empty or unavailable.
    """
    ref_words = normalize_text(reference or "").split()
    hyp_words = normalize_text(hypothesis or "").split()
    if not ref_words:
        return None
    dist = _edit_distance(ref_words, hyp_words)
    return dist / len(ref_words)


# ---------------------------------------------------------------------------
# Aggregate helpers
# ---------------------------------------------------------------------------

@dataclass
class OCRMetricsSummary:
    """Aggregate OCR metrics over a collection of samples."""

    sample_count: int = 0
    evaluated_count: int = 0    # Samples with OCR ground truth
    skipped_count: int = 0      # Samples without OCR ground truth
    cer_values: list[float] = field(default_factory=list)
    wer_values: list[float] = field(default_factory=list)

    @property
    def mean_cer(self) -> float | None:
        return sum(self.cer_values) / len(self.cer_values) if self.cer_values else None

    @property
    def mean_wer(self) -> float | None:
        return sum(self.wer_values) / len(self.wer_values) if self.wer_values else None

    def add(self, reference: str | None, hypothesis: str | None) -> None:
        self.sample_count += 1
        cer = character_error_rate(reference, hypothesis)
        wer = word_error_rate(reference, hypothesis)
        if cer is None or wer is None:
            self.skipped_count += 1
            return
        self.evaluated_count += 1
        self.cer_values.append(cer)
        self.wer_values.append(wer)

    def to_dict(self) -> dict:
        return {
            "sample_count": self.sample_count,
            "evaluated_count": self.evaluated_count,
            "skipped_count": self.skipped_count,
            "mean_cer": round(self.mean_cer, 4) if self.mean_cer is not None else None,
            "mean_wer": round(self.mean_wer, 4) if self.mean_wer is not None else None,
        }
