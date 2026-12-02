"""OCR adapter: PaddleOCR first, with optional Tesseract fallback.

PaddleOCR is optional at import time so the app can still start when it is not installed.
The PaddleOCR 2.x API is targeted; pinning the major version avoids 3.x API changes.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from modules.document_intelligence.label_extraction import page_segments
from modules.document_intelligence.preprocessing import preprocess_page
from schemas.extraction import PageExtraction


# Upright pages read at about 0.99 mean confidence, upside-down ones at about 0.7.
ANGLE_RETRY_BELOW = 0.85


# Pages tilted by less than this are read as they are; more than the maximum is not a skew.
DESKEW_MIN_DEGREES = 1.0
DESKEW_MAX_DEGREES = 20.0
DESKEW_RESIDUAL_DEGREES = 0.5


def rotate_page(image: np.ndarray, degrees: float) -> np.ndarray:
    """Turn a page counter-clockwise, enlarging the canvas so that no corner is cut off."""
    if degrees == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    h, w = image.shape[:2]
    matrix = _rotation_matrix(image.shape, degrees)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
    return cv2.warpAffine(image, matrix, (new_w, new_h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))


def _rotation_matrix(shape: tuple[int, ...], degrees: float) -> np.ndarray:
    h, w = shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    matrix[0, 2] += round(h * sin + w * cos) / 2 - w / 2
    matrix[1, 2] += round(h * cos + w * sin) / 2 - h / 2
    return matrix


def unrotate_box(box: dict[str, float], degrees: float, original_shape: tuple[int, ...]) -> dict[str, float]:
    """Map a box on a page turned by ``rotate_page`` back onto the original image (axis-aligned bounds)."""
    if not degrees:
        return dict(box)
    if degrees == 180:
        h, w = original_shape[:2]
        return {"x1": w - box["x2"], "y1": h - box["y2"], "x2": w - box["x1"], "y2": h - box["y1"]}
    inverse = cv2.invertAffineTransform(_rotation_matrix(original_shape, degrees))
    corners = np.array([[box["x1"], box["y1"], 1], [box["x2"], box["y1"], 1],
                        [box["x2"], box["y2"], 1], [box["x1"], box["y2"], 1]], dtype=float)
    xs, ys = (corners @ inverse.T).T
    return {"x1": float(xs.min()), "y1": float(ys.min()), "x2": float(xs.max()), "y2": float(ys.max())}


def skew_degrees(result: Any) -> float | None:
    """Page skew from PaddleOCR's text-line outlines, or None if the lines disagree.

    Each outline starts top-left, then top-right; a line sloping down to the right gives
    a positive angle, which rotate_page undoes when given the same angle.
    """
    page = result[0] if isinstance(result, list) and len(result) == 1 and isinstance(result[0], list) else result
    angles = []
    for item in page or []:
        try:
            (x1, y1), (x2, y2) = item[0][0][:2], item[0][1][:2]
        except (TypeError, ValueError, IndexError):
            continue
        length = math.hypot(x2 - x1, y2 - y1)
        if length >= 60:  # short words give unreliable angles
            angles.append(math.degrees(math.atan2(y2 - y1, x2 - x1)))
    if len(angles) < 3:
        return None
    angles.sort()
    low, mid, high = (angles[int(q * (len(angles) - 1))] for q in (0.25, 0.5, 0.75))
    # Mixed orientations (rotated stamps, sideways margin text) are not a page skew.
    return mid if high - low <= 2.0 else None


def _mean_confidence(blocks: list[dict[str, Any]]) -> float:
    return sum(b["confidence"] for b in blocks) / len(blocks) if blocks else 0.0


@dataclass
class OCRResult:
    text: str
    blocks: list[dict[str, Any]]
    engine: str
    warnings: list[str]
    # Degrees the page was turned before reading (180 if upside down, else a small skew
    # correction); 0 if read as given. Boxes then refer to the turned page: see rotate_page.
    rotation: float = 0.0

    @property
    def upside_down(self) -> bool:
        return self.rotation == 180


class DocumentOCR:
    def __init__(self, prefer_paddle: bool = True, use_gpu: bool = False, language: str = "en"):
        self.prefer_paddle = prefer_paddle
        self.use_gpu = use_gpu
        self.language = language
        self._paddle = None
        self._paddle_error: str | None = None
        # PaddlePaddle's CPU kernels fail ("could not execute a primitive") when a model
        # created on one thread is used from another, as Streamlit reruns do. All Paddle
        # work therefore runs on this one thread, whichever thread calls extract().
        self._paddle_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="paddleocr")

    def _get_paddle(self):
        if self._paddle_error is not None:  # do not retry a failed import on every page
            return None
        if self._paddle is not None:
            return self._paddle
        try:
            from paddleocr import PaddleOCR
            self._paddle = PaddleOCR(use_angle_cls=True, lang=self.language, use_gpu=self.use_gpu, show_log=False)
            return self._paddle
        except Exception as exc:
            self._paddle_error = str(exc)
            return None

    @staticmethod
    def _lines(blocks: list[dict[str, Any]], words: bool = False) -> str:
        """Join blocks in reading order, keeping line breaks (needed to pair labels and values)."""
        page = PageExtraction(page_number=1, text_blocks=blocks, ocr_engine="tesseract" if words else "paddleocr")
        return "\n".join(s.text for s in page_segments(page))

    @staticmethod
    def _parse_paddle_result(result: Any) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        if not result:
            return blocks
        # PaddleOCR 2.x returns [ [ [polygon, (text, score)], ... ] ] for one image.
        page_result = result[0] if isinstance(result, list) and len(result) == 1 and isinstance(result[0], list) else result
        for item in page_result or []:
            try:
                polygon, recognition = item[0], item[1]
                text, confidence = recognition[0], float(recognition[1])
                xs = [float(point[0]) for point in polygon]
                ys = [float(point[1]) for point in polygon]
                blocks.append({
                    "text": str(text).strip(),
                    "confidence": max(0.0, min(1.0, confidence)),
                    "bbox": {"x1": max(0.0, min(xs)), "y1": max(0.0, min(ys)),
                             "x2": max(0.0, max(xs)), "y2": max(0.0, max(ys))},
                })
            except (TypeError, ValueError, IndexError, KeyError):
                continue
        return [block for block in blocks if block["text"]]

    @staticmethod
    def _run_tesseract(image: np.ndarray) -> list[dict[str, Any]]:
        import pytesseract
        from pytesseract import Output
        data = pytesseract.image_to_data(image, output_type=Output.DICT, config="--psm 6")
        blocks = []
        for i, raw_text in enumerate(data.get("text", [])):
            text = str(raw_text).strip()
            try:
                confidence = float(data["conf"][i]) / 100.0
            except (ValueError, TypeError, KeyError):
                confidence = -1
            if not text or confidence < 0:
                continue
            x, y = int(data["left"][i]), int(data["top"][i])
            w, h = int(data["width"][i]), int(data["height"][i])
            blocks.append({"text": text, "confidence": max(0.0, min(1.0, confidence)),
                           "bbox": {"x1": float(x), "y1": float(y),
                                    "x2": float(x + w), "y2": float(y + h)}})
        return blocks

    def _paddle_blocks(self, engine: Any, image: np.ndarray) -> tuple[list[dict[str, Any]], float]:
        """(blocks, degrees the page was turned). Read without the angle classifier first.

        The classifier turns short crops upside down, which reads a lone "9" as "6"
        with high confidence. It is used only when the first pass is unsure. If it
        helps, the page may be upside down: the classifier fixes each line but not
        where the lines are, so labels and values could not be paired. The page is
        then read turned, and is reported as upside down only if that reading is
        confident too. A tilted page is straightened, since labels and values on one row
        stop overlapping beyond about 3 degrees.
        """
        raw = engine.ocr(image, cls=False)
        upright = self._parse_paddle_result(raw)
        if not upright or _mean_confidence(upright) < ANGLE_RETRY_BELOW:
            turned = self._parse_paddle_result(engine.ocr(image, cls=True))
            if (_mean_confidence(turned), len(turned)) > (_mean_confidence(upright), len(upright)):
                rotated = self._parse_paddle_result(engine.ocr(rotate_page(image, 180), cls=False))
                if rotated and _mean_confidence(rotated) >= max(ANGLE_RETRY_BELOW, _mean_confidence(turned) - 0.02):
                    return rotated, 180
                return turned, 0  # only some lines were turned; the page itself is upright
        skew = skew_degrees(raw)
        if skew is not None and DESKEW_MIN_DEGREES <= abs(skew) <= DESKEW_MAX_DEGREES:
            raw_straight = engine.ocr(rotate_page(image, skew), cls=False)
            # Outlines of strongly tilted lines understate the tilt (about 1 degree at 10), so
            # measure what is left and straighten once more from the original if needed.
            residual = skew_degrees(raw_straight)
            if residual is not None and DESKEW_RESIDUAL_DEGREES <= abs(residual) <= DESKEW_MIN_DEGREES * 5:
                skew += residual
                raw_straight = engine.ocr(rotate_page(image, skew), cls=False)
            straight = self._parse_paddle_result(raw_straight)
            # Keep the straightened reading unless it is clearly worse.
            if straight and _mean_confidence(straight) >= _mean_confidence(upright) - 0.03:
                return straight, skew
        return upright, 0

    def extract(self, original_image: np.ndarray) -> OCRResult:
        processed, _ = preprocess_page(original_image)
        warnings: list[str] = []
        paddle_ran = False
        if self.prefer_paddle:
            engine = self._paddle_thread.submit(self._get_paddle).result()
            if engine is not None:
                try:
                    blocks, rotation = self._paddle_thread.submit(self._paddle_blocks, engine, original_image).result()
                    paddle_ran = True
                    if blocks:
                        return OCRResult(self._lines(blocks), blocks, "paddleocr", warnings, rotation)
                    warnings.append("PaddleOCR returned no text blocks.")
                except Exception as exc:
                    warnings.append(f"PaddleOCR failed: {exc}")
            elif self._paddle_error:
                warnings.append(f"PaddleOCR unavailable: {self._paddle_error}")

        try:
            blocks = self._run_tesseract(processed)
            return OCRResult(self._lines(blocks, words=True), blocks, "tesseract", warnings)
        except Exception as exc:
            warnings.append(f"Tesseract unavailable or failed: {exc}")
            if paddle_ran:  # a page without text is a result, not an outage
                return OCRResult("", [], "paddleocr", warnings)
            return OCRResult("", [], "unavailable", warnings)
