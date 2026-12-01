"""End-to-end Developer A pipeline: ingest -> OCR -> classify/extract."""

from __future__ import annotations
from typing import Any

from modules.document_intelligence.ingestion import load_document
from modules.document_intelligence.ocr import DocumentOCR
from modules.document_intelligence.extraction import build_extraction_result


def run_document_intelligence(content: bytes, filename: str, *, dpi: int = 220,
                              use_paddle: bool = True, use_gpu: bool = False,
                              use_llm: bool = True, model: str | None = None):
    document = load_document(content, filename, dpi=dpi)
    ocr = DocumentOCR(prefer_paddle=use_paddle, use_gpu=use_gpu)
    page_results: list[dict[str, Any]] = []
    warnings: list[str] = []
    for page_number, page in enumerate(document.pages, start=1):
        result = ocr.extract(page["image"])
        page_results.append({
            "page_number": page_number,
            "text": result.text,
            "text_blocks": result.blocks,
            "ocr_engine": result.engine,
            "preprocessing_applied": ["grayscale", "mild_nl_means_denoising"],
        })
        warnings.extend(f"Page {page_number}: {warning}" for warning in result.warnings)
    extraction = build_extraction_result(
        filename=document.filename, source_file_hash=document.source_file_hash,
        page_results=page_results, use_llm=use_llm, model=model)
    extraction.warnings.extend(warnings)
    return document, extraction
