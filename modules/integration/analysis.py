"""One call from uploaded bytes to the unified AnalysisReport."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Iterable

from modules.document_intelligence.ingestion import LoadedDocument
from modules.document_intelligence.ocr import DocumentOCR
from modules.document_intelligence.pipeline import run_document_intelligence
from modules.verification.engine import run_verification
from schemas.common import CheckStatus, FindingSeverity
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


# Per-finding actions, ported from the verification team's calculate_risk() recommendations:
# inconsistencies are to be investigated, warnings reviewed. The rule texts say what to look at.
_ACTION_VERB = {CheckStatus.MISMATCH: "Investigate", CheckStatus.MISSING: "Review",
                CheckStatus.UNREADABLE: "Review", CheckStatus.NEEDS_REVIEW: "Review"}
_RULE_ACTIONS = {
    "qr_data_mismatch": "compare the decoded QR data with the printed values and confirm with the issuer",
    "arithmetic_mismatch": "recalculate the totals from the printed components",
    "cross_field_date_mismatch": "check which of the printed dates is correct",
    "invalid_date": "check the printed date against the page image",
    "document_expired": "confirm whether an expired document is acceptable here",
    "required_field_missing": "obtain the missing information from the submitter",
    "required_field_not_located": "check whether these fields are on the page under other labels",
    "field_needs_review": "compare the uncertain values with the page image",
    "metadata_review_indicator": "consider the file history; unusual metadata often has ordinary causes",
    "document_text_unreadable": "review the whole document manually or request a clearer copy",
    "ocr_confidence_low": "compare extracted values with the page image",
    "document_type_unknown": "confirm the document type manually",
    "qr_unreadable": "try reading the QR code with another scanner",
    "barcode_differs": "check what the barcode is meant to contain",
}
_PRIORITY = {CheckStatus.MISMATCH: 0, CheckStatus.MISSING: 1, CheckStatus.UNREADABLE: 2, CheckStatus.NEEDS_REVIEW: 3}


def review_actions(verification: VerificationResult) -> list[str]:
    """One concrete step per finding, inconsistencies first. Empty if nothing was found."""
    severity_order = [s.value for s in FindingSeverity][::-1]  # critical first
    flagged = sorted(findings(verification, INCONSISTENT | WARNING),
                     key=lambda c: (_PRIORITY[c.status], severity_order.index(c.severity.value)))
    actions = []
    for check in flagged:
        where = f" (page {check.page_number})" if check.page_number else ""
        step = _RULE_ACTIONS.get(check.rule_id or "")
        if step is None and check.rule_id and check.rule_id.startswith("required_"):
            step = "check the page image for the expected element"
        actions.append(f"{_ACTION_VERB[check.status]}: {check.check_name}{where} - {step or check.description}")
    if verification.warnings:
        actions.append("Review: checks that could not be completed - see the processing messages.")
    return list(dict.fromkeys(actions))  # repeated checks would repeat the same step


def build_report(extraction: ExtractionResult, verification: VerificationResult) -> AnalysisReport:
    if extraction.source_file_hash != verification.source_file_hash:
        raise ValueError("Extraction and verification belong to different files.")
    return AnalysisReport(
        filename=extraction.filename, source_file_hash=extraction.source_file_hash, extraction=extraction,
        verification=verification, generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        review_recommendation=recommend(verification), review_actions=review_actions(verification))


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
