"""PDF metadata and file properties. Indicators prompt a look; they never prove tampering."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from hashlib import sha256

import pymupdf

from schemas.verification import ForensicMetadata

_PDF_DATE = re.compile(r"D:(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?(?:(Z)|([+-])(\d{2})'?(\d{2})?'?)?")


def parse_pdf_date(raw: str | None) -> datetime | None:
    """Timezone-aware datetime, or None. A missing zone is read as UTC."""
    m = _PDF_DATE.match(raw or "")
    if not m:
        return None
    try:
        parts = [int(g) if g else d for g, d in zip(m.groups()[:6], (1, 1, 1, 0, 0, 0))]
        offset = timedelta(hours=int(m[9]), minutes=int(m[10] or 0)) if m[8] else timedelta()
        return datetime(*parts, tzinfo=timezone(-offset if m[8] == "-" else offset))
    except ValueError:
        return None


def analyse_file(content: bytes, now: datetime) -> ForensicMetadata:
    common = {"sha256": sha256(content).hexdigest(), "file_size_bytes": len(content)}
    if b"%PDF-" not in content[:1024]:
        return ForensicMetadata(**common)  # images: no document metadata is analysed
    try:
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            meta = pdf.metadata or {}
            pages = len(pdf)
    except Exception as exc:  # MuPDF raises several types on damaged files
        return ForensicMetadata(**common, indicators=[f"PDF metadata could not be read: {exc}"])

    indicators: list[str] = []
    dates: dict[str, datetime | None] = {}
    for key, name in (("creationDate", "creation"), ("modDate", "modification")):
        raw = (meta.get(key) or "").strip()
        dates[name] = parse_pdf_date(raw)
        if raw and dates[name] is None:
            indicators.append(f"The {name} date is not a valid PDF date ({raw}).")
        # One day of slack for clock and time-zone differences.
        elif dates[name] and dates[name] > now + timedelta(days=1):
            indicators.append(f"The {name} date lies in the future ({dates[name].date()}).")
    if dates["creation"] and dates["modification"] and dates["modification"] < dates["creation"] - timedelta(days=1):
        indicators.append("The modification date is earlier than the creation date.")
    return ForensicMetadata(
        **common,
        metadata_available=any((meta.get(k) or "").strip() for k in ("creationDate", "modDate", "creator", "producer")),
        creation_date=meta.get("creationDate") or None, modification_date=meta.get("modDate") or None,
        creator=meta.get("creator") or None, producer=meta.get("producer") or None,
        page_count=pages or None, encrypted=bool(meta.get("encryption")), indicators=indicators)
