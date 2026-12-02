"""End-to-end Developer A pipeline: ingest -> OCR -> classify/extract."""

from __future__ import annotations
from typing import Any

from modules.document_intelligence.ingestion import load_document
from modules.document_intelligence.ocr import DocumentOCR, OCRResult, rotate_page
from modules.document_intelligence.extraction import build_extraction_result


def run_document_intelligence(content: bytes, filename: str, *, dpi: int = 220,
                              use_paddle: bool = True, use_gpu: bool = False,
                              use_llm: bool = True, model: str | None = None,
                              ocr: DocumentOCR | None = None, text_source: str = "auto"):
    """Return (LoadedDocument, ExtractionResult).

    text_source: "ocr" uses OCR only; "text_layer" uses the PDF text layer only; "auto"
    uses OCR and falls back to the text layer, page by page, when no OCR engine works.
    Pass ``ocr`` to reuse a loaded engine across documents.
    """
    if text_source not in ("auto", "ocr", "text_layer"):
        raise ValueError(f"Unknown text_source {text_source!r}")
    document = load_document(content, filename, dpi=dpi)
    ocr = ocr or DocumentOCR(prefer_paddle=use_paddle, use_gpu=use_gpu)
    page_results: list[dict[str, Any]] = []
    warnings: list[str] = []
    for page_number, page in enumerate(document.pages, start=1):
        layer = page.get("text_layer") or []
        result = None
        if text_source != "text_layer":
            try:
                result = ocr.extract(page["image"])
            except Exception as exc:  # one unreadable page must not lose the others
                result = OCRResult("", [], "unavailable", [f"OCR failed: {exc}"])
        if layer and (result is None or (text_source == "auto" and result.engine == "unavailable")):
            notes = result.warnings if result else []
            result = OCRResult(DocumentOCR._lines(layer), layer, "pdf_text_layer", notes + (
                ["OCR was unavailable; text was read from the PDF text layer, which can differ from what is "
                 "visible on the page."] if result else []))
        elif result is None:
            result = OCRResult("", [], "unavailable", ["The page has no text layer."])
        preprocessing = ["grayscale", "mild_nl_means_denoising"] if result.engine == "tesseract" else []
        if result.rotation:
            # Turn the page itself, so that preview, visual checks and evidence boxes match the text.
            page["image"] = rotate_page(page["image"], result.rotation)
            if result.upside_down:
                preprocessing.append("rotated_180")
                result.warnings.append("The page was upside down and has been turned before reading.")
            else:
                preprocessing.append(f"deskewed_{result.rotation:+.1f}_degrees")
                result.warnings.append(f"The page was tilted by {abs(result.rotation):.1f} degrees and has been "
                                       "straightened before reading.")
        page_results.append({
            "page_number": page_number,
            "text": result.text,
            "text_blocks": result.blocks,
            "ocr_engine": result.engine,
            # Only Tesseract reads the preprocessed image; PaddleOCR reads the original.
            "preprocessing_applied": preprocessing,
        })
        warnings.extend(f"Page {page_number}: {warning}" for warning in result.warnings)
    extraction = build_extraction_result(
        filename=document.filename, source_file_hash=document.source_file_hash,
        page_results=page_results, use_llm=use_llm, model=model)
    extraction.warnings.extend(warnings)
    return document, extraction
