"""One call from uploaded bytes to the unified AnalysisReport."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Iterable

from modules.document_intelligence.ingestion import LoadedDocument
from modules.document_intelligence.ocr import DocumentOCR
from modules.document_intelligence.pipeline import run_document_intelligence
from modules.verification.engine import run_verification
from schemas.common import CheckStatus
from schemas.extraction import ExtractionResult
from schemas.report import AnalysisReport
from schemas.verification import VerificationResult

INCONSISTENT = {CheckStatus.MISMATCH}
WARNING = {CheckStatus.MISSING, CheckStatus.UNREADABLE, CheckStatus.NEEDS_REVIEW}
_CAVEAT = "This is not a decision about authenticity."


@dataclass
class Analysis:
    report: AnalysisReport
    document: LoadedDocument   # page images, for display only


def findings(verification: VerificationResult, statuses: set[CheckStatus]):
    return [c for c in verification.checks if c.status in statuses]


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def recommend(verification: VerificationResult) -> str:
    inconsistencies, warnings = findings(verification, INCONSISTENT), findings(verification, WARNING)
    if any(c.rule_id == "document_text_unreadable" for c in warnings):
        text = "Review manually: the text could not be read, so the content was not checked."
    elif inconsistencies:
        names = ", ".join(dict.fromkeys(c.check_name for c in inconsistencies))
        text = f"Review recommended: {_count(len(inconsistencies), 'inconsistency', 'inconsistencies')} found ({names})."
    elif warnings:
        text = f"Review suggested: {_count(len(warnings), 'warning', 'warnings')} to look at; no inconsistency was found."
    else:
        text = "The configured checks raised no findings. Apply the usual review procedure."
    if verification.warnings:
        text += " Some checks could not be completed."
    return f"{text} {_CAVEAT}"


def build_report(extraction: ExtractionResult, verification: VerificationResult) -> AnalysisReport:
    if extraction.source_file_hash != verification.source_file_hash:
        raise ValueError("Extraction and verification belong to different files.")
    return AnalysisReport(
        filename=extraction.filename, source_file_hash=extraction.source_file_hash, extraction=extraction,
        verification=verification, generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        review_recommendation=recommend(verification))


def analyze_document(content: bytes, filename: str, *, expected_elements: Iterable[str] = (),
                     today: date | None = None, ocr: DocumentOCR | None = None, use_llm: bool = True,
                     text_source: str = "auto", **options: Any) -> Analysis:
    """Analyse one document. Raises ValueError (DocumentError) if the file cannot be read."""
    document, extraction = run_document_intelligence(
        content, filename, ocr=ocr, use_llm=use_llm, text_source=text_source, **options)
    verification = run_verification(
        original_pages=document.pages, extraction=extraction, source_file_hash=document.source_file_hash,
        original_bytes=content, expected_elements=expected_elements, today=today)
    return Analysis(build_report(extraction, verification), document)
