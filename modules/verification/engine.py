"""Verification entry point: page images + ExtractionResult -> VerificationResult."""

from __future__ import annotations

from datetime import date, datetime, time, timezone
from hashlib import sha256
from typing import Any, Callable, Iterable

from modules.verification import consistency as c
from modules.verification.detections import ERROR_PREFIX, detect_page
from modules.verification.forensics import analyse_file
from modules.verification.risk import assess_risk
from schemas.extraction import ExtractionResult
from schemas.verification import ForensicMetadata, VerificationCheck, VerificationResult

ELEMENTS = frozenset({"qr", "barcode", "stamp", "signature"})


def run_verification(*, original_pages: Iterable[dict[str, Any]], extraction: ExtractionResult, source_file_hash: str,
                     original_bytes: bytes | None = None, expected_elements: Iterable[str] = (),
                     today: date | None = None) -> VerificationResult:
    """Run all checks.

    original_pages: pages from LoadedDocument (dicts with an "image" BGR array).
    original_bytes: the uploaded file, for metadata. Without it metadata is skipped.
    expected_elements: visual elements this document must carry. Nothing is expected by
        default, so a missing QR code or signature is not a finding on its own.
    today: reference date for expiry and metadata (default: the current date).

    A check that crashes is reported in ``warnings`` and does not stop the others.
    """
    if extraction.source_file_hash != source_file_hash:
        raise ValueError("The extraction result belongs to a different file.")
    if original_bytes is not None and sha256(original_bytes).hexdigest() != source_file_hash:
        raise ValueError("The file content does not match the given hash.")
    expected = set(expected_elements)
    if expected - ELEMENTS:
        raise ValueError(f"Unknown visual elements: {sorted(expected - ELEMENTS)}")
    today = today or date.today()
    warnings: list[str] = []

    def guarded(label: str, call: Callable[[], Any], default: Any) -> Any:
        try:
            return call()
        except Exception as exc:
            warnings.append(f"{label} could not be completed: {type(exc).__name__}: {exc}")
            return default

    detections = []
    for number, page in enumerate(original_pages, start=1):
        found = guarded(f"Visual detection on page {number}", lambda: detect_page(page["image"], number), [])
        detections.extend(found)
        warnings.extend(f"Page {d.page_number}, {d.element}: {n}" for d in found for n in d.notes
                        if n.startswith(ERROR_PREFIX))

    forensics = ForensicMetadata(sha256=source_file_hash)
    if original_bytes is not None:
        now = datetime.combine(today, time(), tzinfo=timezone.utc)
        forensics = guarded("Metadata analysis", lambda: analyse_file(original_bytes, now), forensics)

    readable = any(p.text.strip() for p in extraction.pages)
    plan: list[tuple[str, Callable[[], list[VerificationCheck]]]] = [
        ("Text check", lambda: c.check_text(extraction)),
        ("Expected elements", lambda: c.check_expected_elements(detections, expected)),
        ("Metadata check", lambda: c.check_metadata(forensics) if original_bytes is not None else []),
    ]
    if readable:  # without text, content checks would report everything as missing
        plan += [
            ("Document type check", lambda: c.check_document_type(extraction)),
            ("Required fields", lambda: c.check_required_fields(extraction) if c.fields_for(
                extraction.document_type) else []),
            ("Field quality", lambda: c.check_field_quality(extraction)),
            ("Date checks", lambda: c.check_dates(extraction)),
            ("Arithmetic checks", lambda: c.check_arithmetic(extraction)),
            ("Expiry check", lambda: c.check_expiry(extraction, today)),
            ("QR comparison", lambda: c.check_qr_payload(extraction, detections)),
            ("Barcode comparison", lambda: c.check_barcode(extraction, detections)),
        ]
    checks = [check for label, call in plan for check in guarded(label, call, [])]
    return VerificationResult(source_file_hash=source_file_hash, detections=detections, forensics=forensics,
                              checks=checks, risk_assessment=assess_risk(checks), warnings=warnings)
