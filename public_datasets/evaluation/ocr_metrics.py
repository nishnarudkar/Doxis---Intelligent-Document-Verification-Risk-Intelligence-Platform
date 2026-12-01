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
from functools import lru_cache
from typing import Sequence

from public_datasets.normalization.normalize_annotations import normalize_text


# ---------------------------------------------------------------------------
# Edit distance (Levenshtein)
# ---------------------------------------------------------------------------

def _edit_distance(a: Sequence, b: Sequence) -> int:
    """Levenshtein distance. A shared prefix/suffix never changes it, so it is cut off."""
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    end = 0
    while end < min(len(a), len(b)) - start and a[-1 - end] == b[-1 - end]:
        end += 1
    return _levenshtein(tuple(a[start:len(a) - end]), tuple(b[start:len(b) - end]))


@lru_cache(maxsize=8)  # the same pair is scored overall and per document type
def _levenshtein(a: tuple, b: tuple) -> int:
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

def _units(text: str | None, level: str, ignore_case: bool) -> list[str]:
    text = normalize_text(text or "")
    if ignore_case:
        text = text.casefold()
    return list(text) if level == "char" else text.split()


def character_error_rate(reference: str | None, hypothesis: str | None,
                         ignore_case: bool = False) -> float | None:
    """Compute CER = edit_distance(ref_chars, hyp_chars) / len(ref_chars).

    Returns None when the reference is empty or unavailable.
    A CER > 1.0 is possible when the hypothesis is much longer than the reference.
    """
    ref = _units(reference, "char", ignore_case)
    return _edit_distance(ref, _units(hypothesis, "char", ignore_case)) / len(ref) if ref else None


# ---------------------------------------------------------------------------
# WER
# ---------------------------------------------------------------------------

def word_error_rate(reference: str | None, hypothesis: str | None,
                    ignore_case: bool = False) -> float | None:
    """Compute WER = edit_distance(ref_words, hyp_words) / len(ref_words).

    Returns None when the reference is empty or unavailable.
    """
    ref = _units(reference, "word", ignore_case)
    return _edit_distance(ref, _units(hypothesis, "word", ignore_case)) / len(ref) if ref else None


def reading_order_text(blocks: Sequence[tuple[str, float, float, float, float]]) -> str:
    """Join (text, x1, y1, x2, y2) blocks top-to-bottom, left-to-right.

    Annotators and OCR engines list blocks in different orders. Applying the same
    ordering to both sides stops CER/WER from measuring list order.
    """
    rows: list[list] = []
    for block in sorted(blocks, key=lambda b: (b[2] + b[4]) / 2):
        centre = (block[2] + block[4]) / 2
        # Same row when the centre falls inside the row's first block.
        if rows and rows[-1][0][2] <= centre <= rows[-1][0][4]:
            rows[-1].append(block)
        else:
            rows.append([block])
    return " ".join(b[0] for row in rows for b in sorted(row, key=lambda b: b[1]))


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
    ignore_case: bool = False
    char_edits: float = 0
    char_total: int = 0
    word_edits: float = 0
    word_total: int = 0

    @property
    def mean_cer(self) -> float | None:
        return sum(self.cer_values) / len(self.cer_values) if self.cer_values else None

    @property
    def mean_wer(self) -> float | None:
        return sum(self.wer_values) / len(self.wer_values) if self.wer_values else None

    def add(self, reference: str | None, hypothesis: str | None, score_words: bool = True) -> None:
        self.sample_count += 1
        cer = character_error_rate(reference, hypothesis, self.ignore_case)
        if cer is None:
            self.skipped_count += 1
            return
        self.evaluated_count += 1
        self.cer_values.append(cer)
        chars = len(_units(reference, "char", self.ignore_case))
        self.char_edits += cer * chars
        self.char_total += chars
        if score_words:
            wer = word_error_rate(reference, hypothesis, self.ignore_case)
            words = len(_units(reference, "word", self.ignore_case))
            self.wer_values.append(wer)
            self.word_edits += wer * words
            self.word_total += words

    def to_dict(self) -> dict:
        return {
            "sample_count": self.sample_count,
            "evaluated_count": self.evaluated_count,
            "skipped_count": self.skipped_count,
            "ignore_case": self.ignore_case,
            "corpus_cer": round(self.char_edits / self.char_total, 4) if self.char_total else None,
            "corpus_wer": round(self.word_edits / self.word_total, 4) if self.word_total else None,
            "mean_cer": round(self.mean_cer, 4) if self.mean_cer is not None else None,
            "mean_wer": round(self.mean_wer, 4) if self.mean_wer is not None else None,
        }
