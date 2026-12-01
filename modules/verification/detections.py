"""Adapter from modules.visual_detection (dicts) to the DetectionResult contract."""

from __future__ import annotations

from typing import Any

from modules import visual_detection
from schemas.common import BoundingBox
from schemas.verification import DetectionResult

ERROR_PREFIX = "Detector error: "
_CODE_NOTE = "Decoding does not establish who issued the code or whether the document is authentic."
_MARK_NOTE = "Visual presence heuristic only; not evidence of genuineness or signer identity."


def _box(raw: Any) -> BoundingBox | None:
    if not isinstance(raw, dict):
        return None
    x, y = max(0.0, float(raw["x"])), max(0.0, float(raw["y"]))
    # Clamp: a detector may place a corner slightly outside the page.
    return BoundingBox(x1=x, y1=y, x2=max(x, float(raw["x"] + raw["width"])), y2=max(y, float(raw["y"] + raw["height"])))


def _codes(element: str, raw: dict[str, Any], page: int) -> list[DetectionResult]:
    method = str(raw.get("method", element))
    codes = raw.get("codes") or ([{"data": raw.get("data", "")}] if raw.get("detected") else [])
    if not codes:
        notes = [f"{ERROR_PREFIX}{raw['error']}"] if raw.get("error") else []
        return [DetectionResult(element=element, detected=False, page_number=page, method=method, notes=notes)]
    return [DetectionResult(
        element=element, detected=True, page_number=page, bbox=_box(c.get("bounding_box")),
        decoded_data=c.get("data") or None, method=method,
        notes=[_CODE_NOTE] if c.get("data") else ["Detected but could not be decoded."]) for c in codes]


def _mark(element: str, raw: dict[str, Any], page: int) -> DetectionResult:
    candidates = raw.get("candidates") or []
    notes = [_MARK_NOTE]
    if raw.get("error"):
        notes.append(f"{ERROR_PREFIX}{raw['error']}")
    return DetectionResult(
        element=element, detected=bool(raw.get("detected")), page_number=page,
        # Several candidates have no single location worth showing.
        bbox=_box(candidates[0]) if len(candidates) == 1 else None,
        method=str(raw.get("method", element)), notes=notes)


def failed(detection: DetectionResult) -> bool:
    """The detector crashed, so nothing is known about this element on this page."""
    return any(note.startswith(ERROR_PREFIX) for note in detection.notes)


def detect_page(image: Any, page: int) -> list[DetectionResult]:
    """All detections on one page; one entry per QR/barcode found."""
    return [
        *_codes("qr", visual_detection.detect_qr(image), page),
        *_codes("barcode", visual_detection.detect_barcode(image), page),
        _mark("stamp", visual_detection.detect_stamp_presence(image), page),
        _mark("signature", visual_detection.detect_signature_presence(image), page),
    ]
