"""Parsing and normalization of text, amounts and dates (shared by modules and evaluation)."""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any


# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------

def normalize_text(text: str | None) -> str:
    """NFKC-normalise, collapse whitespace and strip. Case is preserved."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_text_for_comparison(text: str | None) -> str:
    """Case- and punctuation-insensitive form of *text*.

    Separators between digits and a leading minus are significant and kept, so
    "12.34" never equals "1234". Combining marks (Indic scripts) are kept too.
    """
    text = normalize_text(text).casefold()
    out: list[str] = []
    for i, ch in enumerate(text):
        if unicodedata.category(ch)[0] not in "PS":
            out.append(ch)
            continue
        before = text[i - 1] if i else " "
        after = text[i + 1] if i + 1 < len(text) else " "
        if after.isdigit() and (before.isdigit() or (ch in "-\u2212" and not before.isalnum())):
            out.append(ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


# ---------------------------------------------------------------------------
# Numeric / currency normalisation
# ---------------------------------------------------------------------------

_AMOUNT_RE = re.compile(r"[-\u2212]?\d[\d.,' ]*")


def normalize_amount(raw: Any, *, grouping_only: bool = False) -> str | None:
    """Return a plain decimal string, or None when *raw* holds no single number.

    When both separators occur the last one is the decimal point. A lone
    separator followed by exactly three digits is grouping only for a comma;
    "60.000" is ambiguous and stays decimal unless ``grouping_only`` is set
    (for currencies without minor units, such as CORD's rupiah).
    """
    if raw is None:
        return None
    found = _AMOUNT_RE.findall(unicodedata.normalize("NFKC", str(raw)))
    if len(found) != 1:
        return None
    text = re.sub(r"[ ']", "", found[0]).replace("\u2212", "-").rstrip(".,")
    if grouping_only and re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", text):
        return re.sub(r"[.,]", "", text)
    if "," in text and "." in text:
        decimal = max(",.", key=text.rfind)
        group = "." if decimal == "," else ","
        text = text.replace(group, "").replace(decimal, ".")
    elif re.fullmatch(r"-?\d{1,3}(,\d{2,3})*,\d{3}", text) or re.fullmatch(r"-?\d{1,3}(\.\d{3}){2,}", text):
        text = text.replace(",", "").replace(".", "")
    elif len(re.findall(r"[.,]", text)) > 1:
        # "1.800.00": grouping cannot end in two digits, so OCR misread a separator.
        head, _, tail = text.replace(",", ".").rpartition(".")
        text = head.replace(".", "") + "." + tail
    else:
        text = text.replace(",", ".")
    try:
        Decimal(text)
    except InvalidOperation:
        return None
    return text


# ---------------------------------------------------------------------------
# Date normalisation
# ---------------------------------------------------------------------------

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_FULL_MONTHS = {"january", "february", "march", "april", "june", "july", "august",
                "september", "sept", "october", "november", "december"}


def normalize_date(raw: Any, *, dayfirst: bool = True) -> str | None:
    """Return ISO yyyy-mm-dd, or None if unrecognised or not a real date.

    Numeric dates are ambiguous; ``dayfirst`` states the dataset's convention
    (all supported datasets are day-first). It is never guessed per value.
    """
    if raw is None:
        return None
    text = normalize_text(str(raw))
    if (iso := _iso_date(text, dayfirst)) is not None:
        return iso
    # A time printed after the date ("15/01/2019 11:05:16AM"). OCR may drop the space, so
    # "20192:47" is tried as "2019" + "2:47" and as "201" + "92:47"; only a real date is kept.
    for m in re.finditer(r"(?<=\d)(?=\s*\d{1,2}:\d{2}(:\d{2})?\s*([ap]\.?m\.?)?$)", text, flags=re.IGNORECASE):
        if (iso := _iso_date(text[:m.start()].rstrip(), dayfirst)) is not None:
            return iso
    return None


def _iso_date(text: str, dayfirst: bool) -> str | None:
    if m := re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", text):
        year, month, day = m.groups()
    elif m := re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2})", text):
        day, month, year = m.groups() if dayfirst else (m[2], m[1], m[3])
    elif m := re.fullmatch(r"(\d{1,2})[ \-/]([A-Za-z]+)[ \-/,]+(\d{4}|\d{2})", text):
        day, month, year = m.groups()
    elif m := re.fullmatch(r"([A-Za-z]+) (\d{1,2}),? (\d{4})", text):
        month, day, year = m.groups()
    else:
        return None
    if month.isalpha():
        name = month.lower()
        if name[:3] not in _MONTHS or (len(name) > 3 and name not in _FULL_MONTHS):
            return None
        month = _MONTHS.index(name[:3]) + 1
    y = int(year)
    if len(year) == 2:
        y += 2000 if y < 70 else 1900
    try:
        return date(y, int(month), int(day)).isoformat()
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Field names and field values
# ---------------------------------------------------------------------------

_AMOUNT_WORDS = {"amount", "total", "price", "rent", "tax", "subtotal", "tip"}


def field_key(name: str) -> str:
    """snake_case key, used to compare free-form labels with extractor output."""
    return re.sub(r"[\W_]+", "_", normalize_text(name).casefold()).strip("_")


def canonical_value(field_name: str, value: Any, *, grouping_only: bool = False) -> str:
    """Comparable form of a value; kind (date/amount/text) comes from the name."""
    words = set(field_key(field_name).split("_"))
    if "date" in words and (iso := normalize_date(value)):
        return iso
    if words & _AMOUNT_WORDS and (amount := normalize_amount(value, grouping_only=grouping_only)):
        return format(Decimal(amount).normalize(), "f")
    text = normalize_text("" if value is None else str(value))
    return normalize_text_for_comparison(text) or text


def is_regular_amount(raw: Any) -> bool:
    """False for number formats that only make sense if a separator was misread."""
    found = _AMOUNT_RE.findall(unicodedata.normalize("NFKC", str(raw)))
    text = re.sub(r"[ ']", "", found[0]).rstrip(".,") if len(found) == 1 else ""
    return re.fullmatch(r"[-\u2212]?(\d+([.,]\d+)?|\d{1,3}(,\d{2,3})*,\d{3}(\.\d{1,2})?|\d{1,3}(\.\d{3})+(,\d{1,2})?)",
                        text) is not None


# Names used by the processing modules.
parse_amount = normalize_amount
parse_date = normalize_date


def contains_text(haystack: str, needle: str) -> bool:
    """True if ``needle`` occurs in ``haystack`` as whole words, ignoring case and punctuation."""
    n = normalize_text_for_comparison(needle)
    return bool(n) and f" {n} " in f" {normalize_text_for_comparison(haystack)} "
