"""OCR adapter: PaddleOCR first, with optional Tesseract fallback.

PaddleOCR is optional at import time so the app can still start when it is not installed.
The PaddleOCR 2.x API is targeted; pinning the major version avoids 3.x API changes.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
import numpy as np

from modules.document_intelligence.label_extraction import page_segments
from modules.document_intelligence.preprocessing import preprocess_page
from schemas.extraction import PageExtraction


# Upright pages read at about 0.99 mean confidence, upside-down ones at about 0.7.
ANGLE_RETRY_BELOW = 0.85


def _mean_confidence(blocks: list[dict[str, Any]]) -> float:
    return sum(b["confidence"] for b in blocks) / len(blocks) if blocks else 0.0


@dataclass
class OCRResult:
    text: str
    blocks: list[dict[str, Any]]
    engine: str
    warnings: list[str]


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

    def _paddle_blocks(self, engine: Any, image: np.ndarray) -> list[dict[str, Any]]:
        """Read without the 180-degree angle classifier first.

        The classifier turns short crops upside down, which reads a lone "9" as "6"
        with high confidence. It is used only when the first pass is unsure, as on
        rotated pages, and the more confident reading is kept.
        """
        upright = self._parse_paddle_result(engine.ocr(image, cls=False))
        if upright and _mean_confidence(upright) >= ANGLE_RETRY_BELOW:
            return upright
        turned = self._parse_paddle_result(engine.ocr(image, cls=True))
        return max((upright, turned), key=lambda blocks: (_mean_confidence(blocks), len(blocks)))

    def extract(self, original_image: np.ndarray) -> OCRResult:
        processed, _ = preprocess_page(original_image)
        warnings: list[str] = []
        paddle_ran = False
        if self.prefer_paddle:
            engine = self._paddle_thread.submit(self._get_paddle).result()
            if engine is not None:
                try:
                    blocks = self._paddle_thread.submit(self._paddle_blocks, engine, original_image).result()
                    paddle_ran = True
                    if blocks:
                        return OCRResult(self._lines(blocks), blocks, "paddleocr", warnings)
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
