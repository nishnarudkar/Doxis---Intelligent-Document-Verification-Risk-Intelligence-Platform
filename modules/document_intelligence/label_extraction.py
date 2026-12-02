"""Label/value extraction without a language model.

Reads "Label: value" pairs from text blocks, using block geometry when available. Every
value is copied from the page together with the text and box it came from, so nothing
can be fabricated. Values keep their printed form; parsing happens in the checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from config.document_fields import NON_ITEM_WORDS, fields_for
from schemas.common import BoundingBox, DocumentType, EvidenceSpan
from schemas.extraction import ExtractedField, PageExtraction
from utils.values import field_key, is_regular_amount, parse_amount, parse_date

MIN_OCR_CONFIDENCE = 0.60
_BLANK = re.compile(r"^(\[?\s*blank\s*\]?|[_.\-\s]+|n/?a)$", re.IGNORECASE)
_MAX_LABEL_WORDS = 6
_EVIDENCE_SOURCE = {"pdf_text_layer": "pdf_text_layer"}


@dataclass(frozen=True)
class Segment:
    text: str
    page: int
    bbox: BoundingBox | None
    confidence: float | None
    source: str


@dataclass(frozen=True)
class LabelValue:
    label: str              # as printed
    key: str                # snake_case
    value: str              # "" when the label is printed without a value
    segment: Segment        # where the value (or, if blank, the label) is

    def evidence(self) -> EvidenceSpan:
        s = self.segment
        return EvidenceSpan(page_number=s.page, text=s.text, bbox=s.bbox, source=s.source)


# Two boxes are on one row when they overlap vertically by this share of the smaller one.
# Centre-in-box tests break on slightly rotated photos, where a value sits higher or lower
# than its label; boxes keep original-page coordinates, so the page is not deskewed.
SAME_ROW_OVERLAP = 0.4


def same_row(a: BoundingBox, b: BoundingBox) -> bool:
    overlap = min(a.y2, b.y2) - max(a.y1, b.y1)
    return overlap >= SAME_ROW_OVERLAP * min(a.y2 - a.y1, b.y2 - b.y1)


def group_rows(blocks: list[Any], box=lambda b: b.bbox) -> list[list[Any]]:
    """Group blocks into visual rows, top to bottom and left to right."""
    rows: list[list[Any]] = []
    for block in sorted(blocks, key=lambda b: box(b).y1 + box(b).y2):
        if rows and any(same_row(box(block), box(other)) for other in rows[-1]):
            rows[-1].append(block)
        else:
            rows.append([block])
    return [sorted(row, key=lambda b: box(b).x1) for row in rows]


def page_segments(page: PageExtraction) -> list[Segment]:
    """Text segments of a page in reading order. Words on one line are joined."""
    source = _EVIDENCE_SOURCE.get(page.ocr_engine or "", "ocr")
    blocks = [b for b in page.text_blocks if b.text.strip()]
    if not blocks or any(b.bbox is None for b in blocks):
        return [Segment(line.strip(), page.page_number, None, None, source)
                for line in page.text.splitlines() if line.strip()]
    segments: list[Segment] = []
    for row in group_rows(blocks):
        current: list[Any] = []
        for block in row + [None]:
            if current and block is not None and page.ocr_engine == "tesseract":
                gap = block.bbox.x1 - current[-1].bbox.x2
                if gap < 1.2 * (current[-1].bbox.y2 - current[-1].bbox.y1):
                    current.append(block)
                    continue
            if current:
                confidences = [b.confidence for b in current if b.confidence is not None]
                segments.append(Segment(
                    " ".join(b.text.strip() for b in current), page.page_number,
                    BoundingBox(x1=current[0].bbox.x1, y1=min(b.bbox.y1 for b in current),
                                x2=max(b.bbox.x2 for b in current), y2=max(b.bbox.y2 for b in current)),
                    min(confidences) if confidences else None, source))
            current = [block] if block is not None else []
    return segments


def _split_label(text: str) -> tuple[str, str] | None:
    label, sep, value = text.partition(":")
    # "10:30" is not a label; neither is a URL scheme or a whole sentence.
    if not sep or not re.search(r"[^\W\d_]", label) or value.startswith("//"):
        return None
    return (label.strip(), value.strip()) if len(label.split()) <= _MAX_LABEL_WORDS else None


def _neighbour(segments: list[Segment], i: int, taken: set[int], is_label) -> int | None:
    """Index of the segment holding the value of label ``i``."""
    me = segments[i]
    free = [j for j, s in enumerate(segments)
            if j != i and j not in taken and s.page == me.page and not is_label(j)]
    if me.bbox is None:
        return i + 1 if i + 1 in free else None
    a, height = me.bbox, me.bbox.y2 - me.bbox.y1
    boxed = [j for j in free if segments[j].bbox is not None]
    right = [j for j in boxed if same_row(a, segments[j].bbox) and segments[j].bbox.x1 >= a.x2 - height]
    if right:
        nearest = min(right, key=lambda j: segments[j].bbox.x1)
        # A label in between means the value belongs to that label.
        between = any(is_label(j) and s.bbox and s.page == me.page and j != i
                      and same_row(a, s.bbox) and a.x2 <= s.bbox.x1 < segments[nearest].bbox.x1
                      for j, s in enumerate(segments))
        return None if between else nearest
    below = [j for j in boxed if a.y2 - height / 2 <= segments[j].bbox.y1 <= a.y2 + 1.5 * height
             and segments[j].bbox.x1 < a.x2 and segments[j].bbox.x2 > a.x1]
    if not below:
        return None
    return min(below, key=lambda j: segments[j].bbox.y1)


def read_labels(pages: list[PageExtraction], document_type: DocumentType | None = None) -> list[LabelValue]:
    """All label/value pairs, in reading order. Repeated labels are all returned."""
    known = {field_key(label) for spec in fields_for(document_type) for label in spec.labels} if document_type else set()
    out: list[LabelValue] = []
    for page in pages:
        segments = page_segments(page)
        # Known labels are accepted without a colon: OCR drops colons easily. A bare word
        # such as "name" or "total" is too common for that.
        bare = {i for i, s in enumerate(segments)
                if (k := field_key(s.text)) in known and "_" in k}
        split = [_split_label(s.text) for s in segments]

        def is_label(j: int) -> bool:
            return j in bare or split[j] is not None

        taken: set[int] = set()
        for i, segment in enumerate(segments):
            if not is_label(i):
                continue
            label, value = split[i] or (segment.text, "")
            where = segment
            if value and not value.strip(".,;:'`"):  # OCR specks after the colon
                value = ""
            if not value and (j := _neighbour(segments, i, taken, is_label)) is not None:
                # Boilerplate headings can sit under an empty label, but a value never
                # spans many words in capitals.
                value, where = segments[j].text, segments[j]
                taken.add(j)
            if _BLANK.match(value):
                value = ""
            if key := field_key(label):
                out.append(LabelValue(label, key, value, where))
    return out


def _needs_review(kind: str, pair: LabelValue) -> bool:
    if kind == "date" and parse_date(pair.value) is None:
        return True
    if kind == "amount" and (parse_amount(pair.value) is None or not is_regular_amount(pair.value)):
        return True
    return pair.segment.confidence is not None and pair.segment.confidence < MIN_OCR_CONFIDENCE


def _as_field(pair: LabelValue, kind: str) -> ExtractedField:
    # No confidence: a label rule has no probability, and OCR confidence (kept on the
    # text blocks) must not be presented as extraction confidence.
    return ExtractedField(value=pair.value, confidence=None, page_number=pair.segment.page,
                          evidence=[pair.evidence()], extraction_method="label_rules",
                          needs_review=_needs_review(kind, pair))


def _items(pairs: list[LabelValue], used: set[str], marks: bool) -> list[LabelValue]:
    found = []
    for pair in pairs:
        words = set(pair.key.split("_"))
        if pair.key in used or words & NON_ITEM_WORDS or parse_amount(pair.value) is None:
            continue
        if marks:
            ok = re.fullmatch(r"\d{1,3}(\.\d+)?", pair.value) is not None
        else:  # money carries a currency sign/code or decimals; bare integers may be anything
            ok = re.search(r"[A-Z]{2,3}\.?\s*\d|[$€£¥₹]|\d[.,]\d{2}\b", pair.value) is not None
        if ok:
            found.append(pair)
    return found


def extract_by_labels(pages: list[PageExtraction], document_type: DocumentType) -> dict[str, ExtractedField]:
    """Fields of ``document_type`` whose label and value are both printed."""
    pairs = read_labels(pages, document_type)
    fields: dict[str, ExtractedField] = {}
    known: set[str] = set()
    for spec in fields_for(document_type):
        keys = [field_key(label) for label in spec.labels]
        known.update(keys)
        for key in keys:
            pair = next((p for p in pairs if p.key == key and p.value), None)
            blank = any(p.key == key and not p.value for p in pairs)
            if pair:
                fields[spec.name] = _as_field(pair, spec.kind)
            if pair or blank:  # a blank specific label must not fall through to a generic one
                break
    marks = document_type == DocumentType.ACADEMIC_MARKSHEET
    if marks or document_type == DocumentType.INVOICE:
        items = _items(pairs, known, marks)
        if items:
            fields["subject_marks" if marks else "line_items"] = ExtractedField(
                value=[{"label": p.label, "value": p.value} for p in items],
                page_number=items[0].segment.page, evidence=[p.evidence() for p in items],
                extraction_method="label_rules",
                needs_review=any(_needs_review("amount", p) for p in items))
    return fields


def blank_fields(pages: list[PageExtraction], document_type: DocumentType) -> dict[str, EvidenceSpan]:
    """Fields whose label is printed but has no value."""
    pairs = read_labels(pages, document_type)
    blanks: dict[str, EvidenceSpan] = {}
    for spec in fields_for(document_type):
        for key in (field_key(label) for label in spec.labels):
            hits = [p for p in pairs if p.key == key]
            if hits:
                if not any(p.value for p in hits):
                    blanks[spec.name] = hits[0].evidence()
                break
    return blanks
