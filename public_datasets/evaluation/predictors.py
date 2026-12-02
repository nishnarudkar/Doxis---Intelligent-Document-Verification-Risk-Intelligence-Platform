"""Prediction sources for the evaluation runner.

A predictor maps a NormalizedSample to a dict with these optional keys. A key that is
missing or None means "this predictor does not produce that output": the matching
metric is then reported as unsupported, never as a failure.

    ocr_text, text_blocks, bounding_boxes, bbox_level,
    extracted_fields, classification_label, engine, warnings

Predictors:
    none         nothing is predicted; checks loading and reporting only (default)
    echo         returns the ground truth; every available metric must be perfect
    noisy        ground truth with seeded corruption; exercises the failure paths
    oracle-text  ground-truth text through the real classifier/extractor (isolates
                 them from OCR errors; OCR and boxes are unsupported)
    doxis        real Doxis OCR, classification and (optionally) Ollama extraction
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import random
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from config.settings import OLLAMA_BASE_URL, OLLAMA_TEXT_MODEL
from modules.document_intelligence.classification import document_scope
from modules.document_intelligence.extraction import build_extraction_result
from public_datasets.normalization.schema import NormalizedSample

PREDICTOR_NAMES = ("none", "echo", "noisy", "oracle-text", "doxis")
MOCK_PREDICTORS = ("none", "echo", "noisy")


class SampleSkipped(Exception):
    """The sample could not be evaluated. ``reason`` is aggregated in the report."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


class PredictorUnavailable(RuntimeError):
    """A component the user asked for is not available; nothing was evaluated."""


def mock_predict(sample: NormalizedSample) -> dict[str, Any]:
    return {}


def echo_predict(sample: NormalizedSample) -> dict[str, Any]:
    return {
        "ocr_text": sample.reference_text(),
        "extracted_fields": dict(sample.normalized_fields),
        "classification_label": sample.doxis_label(),
        "bounding_boxes": [b.model_dump() for b in sample.bounding_boxes],
        "bbox_level": sample.metadata.get("bbox_level"),
        "engine": "mock-echo",
    }


class NoisyPredictor:
    """Deterministic corruption of the ground truth (per seed and sample id)."""

    def __init__(self, seed: int = 42, rate: float = 0.1):
        self.seed, self.rate = seed, rate

    def __call__(self, sample: NormalizedSample) -> dict[str, Any]:
        digest = hashlib.sha256(f"{self.seed}:{sample.sample_id}".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))

        def corrupt(text: str) -> str:
            return "".join("#" if rng.random() < self.rate and not c.isspace() else c for c in text)

        out = echo_predict(sample)
        out["ocr_text"] = corrupt(out["ocr_text"])
        out["extracted_fields"] = {k: corrupt(str(v)) for k, v in out["extracted_fields"].items()
                                   if v is not None and rng.random() >= self.rate}
        out["bounding_boxes"] = [b for b in out["bounding_boxes"] if rng.random() >= self.rate]
        if rng.random() < self.rate:
            out["classification_label"] = "general"
        out["engine"] = "mock-noisy"
        return out


def _extract(page: dict[str, Any], name: str, file_hash: str, use_llm: bool,
             model: str | None) -> dict[str, Any]:
    """Run the existing Doxis classification/extraction on one page of text."""
    result = build_extraction_result(filename=name, source_file_hash=file_hash,
                                     page_results=[page], use_llm=use_llm, model=model)
    # build_extraction_result reports LLM failures as warnings. Scoring those empty
    # fields would blame the extractor for an outage.
    failure = next((w for w in result.warnings if w.startswith(
        ("Cannot reach local Ollama", "Ollama returned", "Structured extraction failed"))), None)
    if use_llm and failure:
        raise SampleSkipped("llm_failed", failure)
    return {
        "extracted_fields": {k: v.value for k, v in result.extracted_fields.items()},
        "classification_label": result.document_type.value,
        "document_scope": document_scope(result.document_type, result.pages).value,
        "warnings": result.warnings,
    }


def _drop_unsupported(out: dict[str, Any], sample: NormalizedSample, use_llm: bool) -> dict[str, Any]:
    """Label rules know a fixed set of fields, so free-form questions (FUNSD) need the LLM."""
    if not use_llm and sample.metadata.get("open_vocabulary_fields"):
        out["extracted_fields"] = None
    return out


class OracleTextPredictor:
    def __init__(self, use_llm: bool = False, model: str | None = None):
        self.use_llm, self.model = use_llm, model

    def __call__(self, sample: NormalizedSample) -> dict[str, Any]:
        text = sample.reference_text()
        if not text:
            raise SampleSkipped("no_ground_truth_text")
        if sample.text_blocks:  # one block per line; a single joined line would hide the layout
            text = "\n".join(b.text for b in sample.text_blocks)
        out = _extract({"page_number": 1, "text": text, "ocr_engine": "ground_truth"}, sample.sample_id,
                       hashlib.sha256(text.encode()).hexdigest(), self.use_llm, self.model)
        return {**_drop_unsupported(out, sample, self.use_llm), "engine": "ground-truth-text"}


class DoxisPredictor:
    """Reuses the Doxis ingestion, OCR and extraction components.

    Same steps as ``run_document_intelligence``, but with one DocumentOCR for the whole
    run so PaddleOCR is not reloaded per image. One image is in memory at a time.
    """

    def __init__(self, dataset_root: Path, use_llm: bool = False, use_paddle: bool = True,
                 use_gpu: bool = False, model: str | None = None, language: str = "en", ocr: Any = None):
        from modules.document_intelligence.ocr import DocumentOCR

        self.root = Path(dataset_root).resolve()
        self.use_llm, self.model = use_llm, model
        self.ocr = ocr or DocumentOCR(prefer_paddle=use_paddle, use_gpu=use_gpu, language=language)

    def __call__(self, sample: NormalizedSample) -> dict[str, Any]:
        from modules.document_intelligence.ingestion import load_document
        from modules.document_intelligence.ocr import unrotate_box

        if not sample.source_image_path:
            raise SampleSkipped("image_missing")
        path = (self.root / sample.source_image_path).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise SampleSkipped("image_missing", str(sample.source_image_path))
        try:
            document = load_document(path.read_bytes(), path.name)
        except Exception as exc:  # Pillow/PyMuPDF raise many types for corrupt files
            raise SampleSkipped("image_unreadable", str(exc)) from exc
        image = document.pages[0]["image"]
        ocr = self.ocr.extract(image)
        if ocr.engine == "unavailable":
            raise SampleSkipped("ocr_engine_unavailable", "; ".join(ocr.warnings))
        out = _extract({"page_number": 1, "text": ocr.text, "text_blocks": ocr.blocks, "ocr_engine": ocr.engine},
                       path.name, document.source_file_hash, self.use_llm, self.model)
        out = _drop_unsupported(out, sample, self.use_llm)
        out["warnings"] = [*ocr.warnings, *out["warnings"]]
        return {
            **out,
            "ocr_text": ocr.text,
            "text_blocks": ocr.blocks,
            # OCR straightens tilted or upside-down pages and returns boxes on the turned page;
            # the annotations refer to the original image.
            "bounding_boxes": [unrotate_box(b["bbox"], ocr.rotation, image.shape) for b in ocr.blocks if b.get("bbox")],
            "rotation": ocr.rotation,
            # PaddleOCR detects text lines; Doxis reads Tesseract output word by word.
            "bbox_level": {"paddleocr": "line", "tesseract": "word"}.get(ocr.engine),
            "engine": ocr.engine,
        }


def check_ollama(timeout: float = 5) -> None:
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=timeout):
            return
    except (urllib.error.URLError, OSError) as exc:
        raise PredictorUnavailable(
            f"Ollama is not reachable at {OLLAMA_BASE_URL} ({exc}). Start it or omit --use-llm.") from exc


def check_ocr(ocr: Any = None, use_paddle: bool = True, use_gpu: bool = False) -> Any:
    """Fail fast when no OCR engine works, instead of skipping every sample."""
    from modules.document_intelligence.ocr import DocumentOCR
    import numpy as np

    ocr = ocr or DocumentOCR(prefer_paddle=use_paddle, use_gpu=use_gpu)
    result = ocr.extract(np.full((64, 256, 3), 255, dtype=np.uint8))
    if result.engine == "unavailable":
        raise PredictorUnavailable("No OCR engine is available. " + " | ".join(result.warnings))
    return ocr


def make_predictor(name: str, *, dataset_root: Path | None = None, use_llm: bool = False,
                   use_paddle: bool = True, use_gpu: bool = False, model: str | None = None, seed: int = 42):
    if use_llm and name in ("oracle-text", "doxis"):
        check_ollama()
    if name == "none":
        return mock_predict
    if name == "echo":
        return echo_predict
    if name == "noisy":
        return NoisyPredictor(seed)
    if name == "oracle-text":
        return OracleTextPredictor(use_llm, model)
    if name == "doxis":
        if dataset_root is None:
            raise ValueError("The doxis predictor needs dataset_root")
        ocr = check_ocr(use_paddle=use_paddle, use_gpu=use_gpu)
        return DoxisPredictor(dataset_root, use_llm, model=model, ocr=ocr)
    raise ValueError(f"Unknown predictor {name!r}; choose from {', '.join(PREDICTOR_NAMES)}")


def environment_versions(use_llm: bool = False, model: str | None = None) -> dict[str, str | None]:
    """Versions of everything that can influence results; None = not installed."""
    versions: dict[str, str | None] = {"python": platform.python_version(), "platform": platform.system()}
    for package in ("paddleocr", "paddlepaddle", "pytesseract", "opencv-python-headless", "pymupdf", "pydantic"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        import pytesseract
        versions["tesseract_binary"] = str(pytesseract.get_tesseract_version())
    except Exception:  # missing package, missing binary or unparsable version
        versions["tesseract_binary"] = None
    versions["llm_model"] = (model or OLLAMA_TEXT_MODEL) if use_llm else None
    return versions
