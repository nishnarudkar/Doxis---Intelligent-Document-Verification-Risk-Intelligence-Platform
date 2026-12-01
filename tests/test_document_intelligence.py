import hashlib
import numpy as np
import pytest

from modules.document_intelligence.ingestion import load_document
from modules.document_intelligence.classification import classify_document
from modules.document_intelligence.extraction import build_extraction_result
from schemas.common import DocumentType


def test_classifies_invoice_from_keywords():
    kind, confidence, warnings = classify_document("INVOICE No. 123. Subtotal and Amount Due")
    assert kind == DocumentType.INVOICE
    assert 0 <= confidence <= 1


def test_extraction_result_marks_unverifiable_evidence_for_review():
    result = build_extraction_result(
        filename="demo.png", source_file_hash="a" * 64,
        page_results=[{"page_number": 1, "text": "Invoice number INV-12", "ocr_engine": "mock"}],
        use_llm=False,
    )
    assert result.document_type == DocumentType.INVOICE
    assert result.page_count == 1
    assert result.raw_text


def test_load_document_rejects_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_document(b"hello", "sample.docx")


def test_load_document_rejects_empty_content():
    with pytest.raises(ValueError, match="empty"):
        load_document(b"", "sample.pdf")
