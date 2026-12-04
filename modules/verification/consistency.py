
"""Evidence-based cross-field consistency checks.

Checks document fields, dates, arithmetic, QR and barcode content.

Statuses:
    PASS          Values are consistent.
    MISMATCH      Two comparable values contradict each other.
    MISSING       An expected value is absent.
    UNREADABLE    The required information could not be read.
    NEEDS_REVIEW  Evidence is uncertain and needs human review.
    NOT_APPLICABLE No meaningful comparison is available.

These checks do not establish authenticity or fraud.
"""

from __future__ import annotations

import json
import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

from config.document_fields import fields_for, spec_for
from modules.document_intelligence.label_extraction import (
    MIN_OCR_CONFIDENCE,
    blank_fields,
    read_labels,
)
from modules.verification.detections import failed
from schemas.common import CheckStatus, FindingSeverity
from schemas.extraction import ExtractionResult
from schemas.verification import (
    DetectionResult,
    ForensicMetadata,
    VerificationCheck,
)
from utils.values import (
    canonical_value,
    contains_text,
    field_key,
    parse_amount,
    parse_date,
)

PASS = CheckStatus.PASS
MISMATCH = CheckStatus.MISMATCH
MISSING = CheckStatus.MISSING
UNREADABLE = CheckStatus.UNREADABLE
REVIEW = CheckStatus.NEEDS_REVIEW
NA = CheckStatus.NOT_APPLICABLE

_SEVERITY = {
    PASS: FindingSeverity.INFO,
    NA: FindingSeverity.INFO,
    REVIEW: FindingSeverity.LOW,
    UNREADABLE: FindingSeverity.MEDIUM,
    MISSING: FindingSeverity.MEDIUM,
    MISMATCH: FindingSeverity.HIGH,
}

# Related date fields whose chronological order can be checked.
_DATE_ORDER = (
    ("start_date", "end_date"),
    ("issue_date", "expiry_date"),
    ("date_of_birth", "issue_date"),
)

# Supported aliases for common QR payload keys.
_QR_ALIASES = {
    "document_id": (
        "document_id",
        "document_number",
        "document_no",
        "invoice_id",
        "invoice_no",
        "certificate_number",
        "reference_number",
    ),
    "date": (
        "date",
        "invoice_date",
        "document_date",
        "issue_date",
    ),
    "amount": (
        "amount",
        "total_amount",
        "grand_total",
        "total",
    ),
}


# ---------------------------------------------------------------------
# 1. Common verification check builder
# ---------------------------------------------------------------------

def _check(
    rule: str,
    name: str,
    status: CheckStatus,
    description: str,
    page: int | None = None,
    /,
    **evidence: Any,
) -> VerificationCheck:
    """Build a standard verification result with consistent severity."""

    return VerificationCheck(
        check_name=name,
        rule_id=rule,
        status=status,
        severity=_SEVERITY[status],
        description=description,
        page_number=page,
        evidence=evidence,
    )


def _field_evidence(
    extraction: ExtractionResult,
    name: str,
) -> dict[str, Any]:
    """Return the extracted value and its supporting evidence."""

    field = extraction.extracted_fields[name]

    return {
        "field": name,
        "value": field.value,
        "page": field.page_number,
        "text": [item.text for item in field.evidence],
        "needs_review": field.needs_review,
        "confidence": field.confidence,
        "extraction_method": field.extraction_method,
    }


# ---------------------------------------------------------------------
# 2. OCR text and document type checks
# ---------------------------------------------------------------------

def check_text(
    extraction: ExtractionResult,
) -> list[VerificationCheck]:
    """Check whether OCR produced readable text and usable confidence."""

    if not any(page.text.strip() for page in extraction.pages):
        return [
            _check(
                "document_text_unreadable",
                "Readable text",
                UNREADABLE,
                "No text could be read, so content checks could not run.",
                engines=[
                    page.ocr_engine
                    for page in extraction.pages
                ],
            )
        ]

    scores = [
        block.confidence
        for page in extraction.pages
        for block in page.text_blocks
        if block.confidence is not None
    ]

    mean = (
        round(sum(scores) / len(scores), 3)
        if scores
        else None
    )

    low = (
        mean is not None
        and mean < MIN_OCR_CONFIDENCE
    )

    status = (
        REVIEW
        if low
        else PASS
        if scores
        else NA
    )

    description = (
        "Average OCR confidence is low; values may be misread."
        if low
        else "Average OCR confidence is acceptable."
        if scores
        else "The text source reports no confidence."
    )

    return [
        _check(
            "ocr_confidence_low",
            "OCR confidence",
            status,
            description,
            mean_confidence=mean,
            threshold=MIN_OCR_CONFIDENCE,
            blocks_with_confidence=len(scores),
        )
    ]


def check_document_type(
    extraction: ExtractionResult,
) -> list[VerificationCheck]:
    """Check whether a supported document type was identified."""

    if fields_for(extraction.document_type):
        return []

    return [
        _check(
            "document_type_unknown",
            "Document type",
            REVIEW,
            "The document type was not recognised, so type-specific checks did not run.",
            document_type=extraction.document_type.value,
        )
    ]


# ---------------------------------------------------------------------
# 3. Required field validation
# ---------------------------------------------------------------------

def check_required_fields(
    extraction: ExtractionResult,
) -> list[VerificationCheck]:
    """Identify required fields that are blank or could not be located."""

    output = []

    blanks = blank_fields(
        extraction.pages,
        extraction.document_type,
    )

    missing_unlocated = []

    for spec in fields_for(extraction.document_type):

        if not spec.required:
            continue

        if spec.name in extraction.extracted_fields:
            continue

        if spec.name in blanks:
            span = blanks[spec.name]

            output.append(
                _check(
                    "required_field_missing",
                    f"Required field: {spec.name}",
                    MISSING,
                    f"The label for '{spec.name}' is printed without a value.",
                    span.page_number,
                    field=spec.name,
                    label=span.text,
                )
            )

        else:
            missing_unlocated.append(spec.name)

    if missing_unlocated:
        output.append(
            _check(
                "required_field_not_located",
                "Fields not located",
                REVIEW,
                (
                    "These usual fields were not found. "
                    "They may be absent, unreadable or labelled differently."
                ),
                fields=missing_unlocated,
            )
        )

    return output or [
        _check(
            "required_field_missing",
            "Required fields",
            PASS,
            "All required fields have a value.",
        )
    ]


# ---------------------------------------------------------------------
# 4. Extracted field quality
# ---------------------------------------------------------------------

def _invalid_date(
    extraction: ExtractionResult,
    name: str,
) -> bool:
    """Detect numeric date values that are not valid calendar dates."""

    spec = spec_for(
        extraction.document_type,
        name,
    )

    value = str(
        extraction.extracted_fields[name].value
    )

    numeric_date = re.fullmatch(
        r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}",
        value.strip(),
    )

    return bool(
        spec
        and spec.kind == "date"
        and parse_date(value) is None
        and numeric_date
    )


def check_field_quality(
    extraction: ExtractionResult,
) -> list[VerificationCheck]:
    """Identify extracted values that need human review."""

    weak = []

    for name, field in extraction.extracted_fields.items():

        if not field.needs_review:
            continue

        if _invalid_date(extraction, name):
            continue

        weak.append(name)

    if not weak:
        return []

    return [
        _check(
            "field_needs_review",
            "Uncertain fields",
            REVIEW,
            (
                "These values are uncertain due to weak evidence, "
                "low OCR confidence or unusual formatting."
            ),
            fields=[
                _field_evidence(extraction, name)
                for name in weak
            ],
        )
    ]


# ---------------------------------------------------------------------
# 5. Date consistency
# ---------------------------------------------------------------------

def check_dates(
    extraction: ExtractionResult,
) -> list[VerificationCheck]:
    """Check invalid dates, repeated dates and chronological order."""

    rule = "cross_field_date_mismatch"
    output = []

    fields = extraction.extracted_fields

    specs = [
        spec
        for spec in fields_for(extraction.document_type)
        if spec.kind == "date"
    ]

    parsed = {}

    for spec in specs:

        if spec.name not in fields:
            continue

        value = parse_date(
            fields[spec.name].value
        )

        if value is not None:
            parsed[spec.name] = value

    # Invalid calendar dates.
    for spec in specs:

        if (
            spec.name in fields
            and _invalid_date(extraction, spec.name)
        ):
            output.append(
                _check(
                    "invalid_date",
                    f"Valid date: {spec.name}",
                    MISMATCH,
                    (
                        f"The printed value for '{spec.name}' "
                        "is not a possible calendar date."
                    ),
                    fields[spec.name].page_number,
                    **_field_evidence(extraction, spec.name),
                )
            )

    # Repeated date comparison.
    pairs = read_labels(
        extraction.pages,
        extraction.document_type,
    )

    for spec in specs:

        keys = [
            field_key(label)
            for label in spec.labels
            if "_" in field_key(label)
        ]

        same = [
            pair
            for pair in pairs
            if any(
                pair.key == key
                or pair.key.endswith("_" + key)
                for key in keys
            )
            and parse_date(pair.value) is not None
        ]

        values = {
            parse_date(pair.value)
            for pair in same
        }

        if len(values) > 1:
            output.append(
                _check(
                    rule,
                    f"Repeated date: {spec.name}",
                    MISMATCH,
                    f"'{spec.name}' is printed with different values.",
                    same[0].segment.page,
                    occurrences=[
                        {
                            "label": pair.label,
                            "value": pair.value,
                            "page": pair.segment.page,
                        }
                        for pair in same
                    ],
                )
            )

    # Chronological relationship checks.
    compared = False

    for first, second in _DATE_ORDER:

        if first not in parsed or second not in parsed:
            continue

        compared = True

        if parsed[first] > parsed[second]:

            output.append(
                _check(
                    rule,
                    f"Date order: {first} / {second}",
                    MISMATCH,
                    f"'{first}' is later than '{second}'.",
                    fields[first].page_number,
                    first=_field_evidence(extraction, first),
                    second=_field_evidence(extraction, second),
                )
            )

    if output:
        return output

    return [
        _check(
            rule,
            "Date consistency",
            PASS if compared else NA,
            (
                "Dates are consistent."
                if compared
                else "There are no related dates to compare."
            ),
        )
    ]


# ---------------------------------------------------------------------
# 6. Safe amount and item helpers
# ---------------------------------------------------------------------

def _amount(value: Any) -> Decimal | None:
    """Convert a parsed amount into Decimal, preserving zero values."""

    parsed = parse_amount(value)

    if parsed is None:
        return None

    try:
        return Decimal(str(parsed))

    except (InvalidOperation, ValueError, TypeError):
        return None


def _item_label(
    item: Any,
    index: int,
) -> str:
    """Safely get an item label from extracted data."""

    if isinstance(item, dict):

        label = (
            item.get("label")
            or item.get("name")
        )

        if label is not None and str(label).strip():
            return str(label).strip()

    return f"Item {index}"


def _item_amounts(
    value: Any,
) -> list[Decimal] | None:
    """Parse all item amounts, rejecting incomplete item lists."""

    if not isinstance(value, list) or not value:
        return None

    amounts = []

    for item in value:

        raw = (
            item.get("value")
            if isinstance(item, dict)
            else item
        )

        amount = _amount(raw)

        if amount is None:
            return None

        amounts.append(amount)

    return amounts


# ---------------------------------------------------------------------
# 7. Arithmetic consistency
# ---------------------------------------------------------------------

def check_arithmetic(
    extraction: ExtractionResult,
) -> list[VerificationCheck]:
    """Validate totals, line items, tax, discounts and subject marks."""

    rule = "arithmetic_mismatch"
    fields = extraction.extracted_fields

    def get(name: str) -> Decimal | None:

        if name not in fields:
            return None

        return _amount(fields[name].value)

    def items(name: str) -> list[Decimal] | None:

        if name not in fields:
            return None

        return _item_amounts(fields[name].value)

    def compare(
        title: str,
        parts: dict[str, Decimal],
        total_name: str,
        total: Decimal,
    ) -> VerificationCheck:

        computed = sum(
            parts.values(),
            Decimal("0"),
        )

        correct = (
            abs(computed - total)
            <= Decimal("0.01")
        )

        used = (
            "subject_marks",
            "line_items",
            "subtotal_amount",
            "tax_amount",
            "discount_amount",
            total_name,
        )

        uncertain = [
            name
            for name in used
            if name in fields
            and fields[name].needs_review
        ]

        evidence = {
            "components": {
                key: str(value)
                for key, value in parts.items()
            },
            "computed": str(computed),
            "printed": str(total),
            "total": _field_evidence(
                extraction,
                total_name,
            ),
        }

        if not correct and uncertain:

            return _check(
                rule,
                title,
                REVIEW,
                (
                    f"The components do not add up to the printed "
                    f"{total_name}, but some values are uncertain. "
                    "Check them against the document image."
                ),
                fields[total_name].page_number,
                **evidence,
                uncertain=uncertain,
            )

        return _check(
            rule,
            title,
            PASS if correct else MISMATCH,
            (
                f"The components add up to the printed {total_name}."
                if correct
                else f"The components do not add up to the printed {total_name}."
            ),
            fields[total_name].page_number,
            **evidence,
        )

    checks = []

    # Marksheets.
    marks = items("subject_marks")
    printed_marks = get("printed_total")

    if (
        marks is not None
        and len(marks) > 1
        and printed_marks is not None
    ):

        raw_items = fields["subject_marks"].value

        parts = {
            f"{index}. {_item_label(item, index)}": amount
            for index, (item, amount) in enumerate(
                zip(raw_items, marks),
                start=1,
            )
        }

        checks.append(
            compare(
                "Marks total",
                parts,
                "printed_total",
                printed_marks,
            )
        )

    # Invoice line items.
    lines = items("line_items")
    subtotal = get("subtotal_amount")
    total = get("total_amount")

    labelled = {}

    if lines is not None:

        raw_items = fields["line_items"].value

        labelled = {
            f"{index}. {_item_label(item, index)}": amount
            for index, (item, amount) in enumerate(
                zip(raw_items, lines),
                start=1,
            )
        }

    if lines is not None and subtotal is not None:

        checks.append(
            compare(
                "Subtotal",
                labelled,
                "subtotal_amount",
                subtotal,
            )
        )

    # Invoice grand total.
    if total is not None and (
        subtotal is not None
        or lines is not None
    ):

        parts = (
            {"subtotal": subtotal}
            if subtotal is not None
            else dict(labelled)
        )

        tax = get("tax_amount")
        discount = get("discount_amount")

        if tax is not None:
            parts["tax"] = tax

        if discount is not None:
            parts["discount"] = -abs(discount)

        if len(parts) > 1:

            checks.append(
                compare(
                    "Invoice total",
                    parts,
                    "total_amount",
                    total,
                )
            )

    return checks or [
        _check(
            rule,
            "Arithmetic",
            NA,
            "There are no itemised amounts and total to compare.",
        )
    ]


# ---------------------------------------------------------------------
# 8. Expiry validation
# ---------------------------------------------------------------------

def check_expiry(
    extraction: ExtractionResult,
    today: date,
) -> list[VerificationCheck]:
    """Check whether an extracted expiry date has passed."""

    field = extraction.extracted_fields.get(
        "expiry_date"
    )

    expiry = (
        parse_date(field.value)
        if field
        else None
    )

    if not expiry:

        return [
            _check(
                "document_expired",
                "Expiry date",
                NA,
                "No readable expiry date.",
            )
        ]

    expired = (
        date.fromisoformat(expiry) < today
    )

    return [
        _check(
            "document_expired",
            "Expiry date",
            MISMATCH if expired else PASS,
            (
                f"The document expired on {expiry}."
                if expired
                else "The expiry date has not passed."
            ),
            field.page_number,
            reference_date=today.isoformat(),
            **_field_evidence(extraction, "expiry_date"),
        )
    ]


# ---------------------------------------------------------------------
# 9. QR payload parsing
# ---------------------------------------------------------------------

def _payload(
    text: str,
) -> dict[str, str] | None:
    """Parse JSON or key-value text from a QR payload."""

    if not isinstance(text, str) or not text.strip():
        return None

    try:
        data = json.loads(text)

    except (ValueError, TypeError):
        pairs = [
            line.partition(":")
            for line in re.split(r"[\n;|]", text)
            if ":" in line and "://" not in line
        ]

        data = {
            key.strip(): value.strip()
            for key, _, value in pairs
            if key.strip() and value.strip()
        }

    if not isinstance(data, dict):
        return None

    flat = {}

    for key, value in data.items():

        if isinstance(value, (str, int, float)) and not isinstance(value, bool):

            clean = str(value).strip()

            if clean:
                flat[str(key)] = clean

    return flat or None


def _payload_kind(
    key: str,
) -> str:
    """Infer the type of a QR key."""

    words = set(
        field_key(key).split("_")
    )

    for kind, hints in (
        ("date", {"date", "dob", "issued", "expiry"}),
        ("amount", {"amount", "total", "price"}),
        ("name", {"name", "recipient", "holder", "student", "applicant"}),
        ("id", {"id", "number", "no", "document", "ref", "reference"}),
    ):

        if words & hints:
            return kind

    return "text"


def _qr_field_candidates(
    extraction: ExtractionResult,
    key: str,
    kind: str,
) -> dict[str, Any]:
    """Find extracted fields that can be compared with a QR value."""

    available = {}

    for spec in fields_for(extraction.document_type):

        if spec.name not in extraction.extracted_fields:
            continue

        if spec.kind != kind:
            continue

        available[spec.name] = (
            extraction.extracted_fields[spec.name].value
        )

    exact = field_key(key)

    if exact in available:
        return {
            exact: available[exact]
        }

    # Only use other fields of the same kind when the QR key
    # is not an exact match.
    return available


# ---------------------------------------------------------------------
# 10. QR consistency
# ---------------------------------------------------------------------

def check_qr_payload(
    extraction: ExtractionResult,
    detections: list[DetectionResult],
) -> list[VerificationCheck]:
    """Compare decoded QR values with extracted document information."""

    codes = [
        detection
        for detection in detections
        if detection.element == "qr" and detection.detected
    ]

    if not codes:

        return [
            _check(
                "qr_data_mismatch",
                "QR content",
                NA,
                "No QR code was detected; this is not a finding by itself.",
            )
        ]

    output = []

    for code in codes:

        payload = (
            _payload(code.decoded_data)
            if code.decoded_data is not None
            else None
        )

        if code.decoded_data is None:

            output.append(
                _check(
                    "qr_unreadable",
                    "QR content",
                    UNREADABLE,
                    "A QR code is present but could not be decoded.",
                    code.page_number,
                )
            )

            continue

        if payload is None:

            output.append(
                _check(
                    "qr_data_mismatch",
                    "QR content",
                    NA,
                    "The QR code holds no supported key/value data to compare.",
                    code.page_number,
                    qr_content=code.decoded_data[:500],
                )
            )

            continue

        differences = []
        matched = []
        unclear = []
        elsewhere = []

        for key, value in payload.items():

            kind = _payload_kind(key)

            candidates = _qr_field_candidates(
                extraction,
                key,
                kind,
            )

            canonical_name = f"x_{kind}"

            if any(
                canonical_value(canonical_name, value)
                == canonical_value(canonical_name, candidate)
                for candidate in candidates.values()
            ):

                matched.append(key)
                continue

            if kind == "text" or not candidates:

                if contains_text(extraction.raw_text, value):
                    matched.append(key)
                else:
                    unclear.append(key)

                continue

            # Multiple people can legitimately be named in a document.
            if (
                kind == "name"
                and contains_text(extraction.raw_text, value)
            ):

                elsewhere.append(key)
                continue

            differences.append(
                {
                    "key": key,
                    "qr_value": value,
                    "document_values": candidates,
                }
            )

        if differences:
            status = MISMATCH

        elif elsewhere or (unclear and not matched):
            status = REVIEW

        else:
            status = PASS

        descriptions = {
            MISMATCH: (
                "QR data differs from the values printed on the document."
            ),
            REVIEW: (
                "QR data could not be matched confidently to a specific field."
            ),
            PASS: (
                "The comparable QR data matches the document. "
                "This does not establish who issued it."
            ),
        }

        output.append(
            _check(
                "qr_data_mismatch",
                "QR content",
                status,
                descriptions[status],
                code.page_number,
                differences=differences,
                matched=matched,
                not_compared=unclear,
                printed_elsewhere=elsewhere,
            )
        )

    return output


# ---------------------------------------------------------------------
# 11. Barcode consistency
# ---------------------------------------------------------------------

def check_barcode(
    extraction: ExtractionResult,
    detections: list[DetectionResult],
) -> list[VerificationCheck]:
    """Compare decoded barcode content with document identifiers."""

    def bare(value: Any) -> str:
        return re.sub(
            r"[^A-Z0-9]",
            "",
            str(value).upper(),
        )

    ids = {
        spec.name: extraction.extracted_fields[spec.name].value
        for spec in fields_for(extraction.document_type)
        if spec.kind == "id"
        and spec.name in extraction.extracted_fields
    }

    output = []

    for code in detections:

        if code.element != "barcode" or not code.detected:
            continue

        if not code.decoded_data:

            output.append(
                _check(
                    "barcode_unreadable",
                    "Barcode content",
                    UNREADABLE,
                    "A barcode was detected but its data could not be decoded.",
                    code.page_number,
                )
            )

            continue

        match = any(
            bare(value) == bare(code.decoded_data)
            for value in ids.values()
            if bare(value)
        )

        if match:
            status = PASS
            description = "The barcode matches a document number."

        elif ids:
            status = REVIEW
            description = (
                "The barcode differs from the printed document numbers; "
                "it may contain another type of identifier."
            )

        else:
            status = NA
            description = (
                "No extracted document identifier was available for comparison."
            )

        output.append(
            _check(
                "barcode_differs",
                "Barcode content",
                status,
                description,
                code.page_number,
                barcode=code.decoded_data[:500],
                document_values=ids,
            )
        )

    return output


# ---------------------------------------------------------------------
# 12. Expected visual element validation
# ---------------------------------------------------------------------

def check_expected_elements(
    detections: list[DetectionResult],
    expected: set[str],
) -> list[VerificationCheck]:
    """Check only visual elements explicitly declared as required."""

    output = []

    for element in sorted(expected):

        found = [
            detection
            for detection in detections
            if detection.element == element and detection.detected
        ]

        element_results = [
            detection
            for detection in detections
            if detection.element == element
        ]

        unchecked = (
            not element_results
            or any(
                failed(detection)
                for detection in element_results
            )
        )

        if not found and unchecked:

            rule = f"required_{element}_unreadable"
            status = UNREADABLE
            description = (
                f"The expected {element} could not be checked "
                "because detection failed."
            )

        elif not found:

            rule = f"required_{element}_not_detected"
            status = MISSING
            description = (
                f"An expected {element} was not detected."
            )

        elif element in ("qr", "barcode") and not any(
            detection.decoded_data
            for detection in found
        ):

            rule = f"required_{element}_unreadable"
            status = UNREADABLE
            description = (
                f"The expected {element} was detected but could not be decoded."
            )

        else:

            rule = f"required_{element}_not_detected"
            status = PASS
            description = (
                f"A {element} was detected. "
                "Presence does not establish authenticity."
            )

        output.append(
            _check(
                rule,
                f"Expected {element}",
                status,
                description,
                found[0].page_number if found else None,
            )
        )

    return output


# ---------------------------------------------------------------------
# 13. PDF metadata validation
# ---------------------------------------------------------------------

def check_metadata(
    forensics: ForensicMetadata,
) -> list[VerificationCheck]:
    """Convert forensic metadata indicators into a review finding."""

    if (
        not forensics.metadata_available
        and not forensics.indicators
    ):

        return [
            _check(
                "metadata_review_indicator",
                "File metadata",
                NA,
                "The file has no document metadata.",
            )
        ]

    status = (
        REVIEW
        if forensics.indicators
        else PASS
    )

    description = (
        "Unusual metadata. Ordinary software can cause this; "
        "it is not proof of tampering."
        if forensics.indicators
        else "No unusual metadata was found."
    )

    return [
        _check(
            "metadata_review_indicator",
            "File metadata",
            status,
            description,
            indicators=forensics.indicators,
            metadata_available=forensics.metadata_available,
            creation_date=forensics.creation_date,
            modification_date=forensics.modification_date,
            producer=forensics.producer,
            creator=forensics.creator,
        )
    ]
