
import json
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP


# --------------------------------------------------
# 1. Common validation helpers
# --------------------------------------------------

VALID_STATUSES = {"pass", "warning", "fail"}


def _add_check(checks, name, status, details, evidence=None):
    """Add one standardized validation result."""

    if status not in VALID_STATUSES:
        raise ValueError(f"Unsupported validation status: {status}")

    check = {
        "name": name,
        "status": status,
        "details": str(details),
    }

    if evidence is not None:
        check["evidence"] = evidence

    checks.append(check)


def _get_nested(data, *keys, default=None):
    """Safely read nested dictionary values."""

    current = data

    for key in keys:
        if not isinstance(current, dict):
            return default

        current = current.get(key)

    return default if current is None else current


def _safe_string(value):
    """Convert a value to clean text without raising an exception."""

    if value is None:
        return ""

    if isinstance(value, (dict, list, tuple)):
        return ""

    return str(value).strip()


# --------------------------------------------------
# 2. Date normalization
# --------------------------------------------------

def _normalize_date(value):
    """
    Convert supported date formats into YYYY-MM-DD.

    Ambiguous numeric dates use day/month/year first.
    This is a normalization rule, not proof that the
    date printed on a document is correct.
    """

    if value is None:
        return None

    if isinstance(value, datetime):
        return value.date().isoformat()

    if isinstance(value, date):
        return value.isoformat()

    value = _safe_string(value)

    if not value:
        return None

    # Handle ISO timestamps.
    try:
        return datetime.fromisoformat(
            value.replace("Z", "+00:00")
        ).date().isoformat()
    except ValueError:
        pass

    formats = (
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d/%m/%y",
        "%d-%m-%y",
        "%m/%d/%Y",
    )

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            continue

    return None


# --------------------------------------------------
# 3. Amount normalization
# --------------------------------------------------

def _normalize_amount(value):
    """
    Normalize common currency and number formats.

    Examples:
        ₹1,234.50  -> 1234.50
        INR 1234.50 -> 1234.50
        1.234,50   -> 1234.50
        (500.00)   -> -500.00

    Ambiguous single-separator formats are handled
    conservatively.
    """

    if value is None or isinstance(value, bool):
        return None

    text = _safe_string(value)

    if not text:
        return None

    negative = (
        text.startswith("(") and text.endswith(")")
    ) or text.startswith("-")

    text = text.strip("()")

    # Remove currency names and symbols.
    text = re.sub(
        r"(?i)\b(INR|RS|RUPEES?|USD|EUR|GBP)\b",
        "",
        text
    )

    text = re.sub(r"[₹$€£]", "", text)
    text = re.sub(r"\s+", "", text)

    # Keep only digits, separators and sign.
    text = re.sub(r"[^0-9,.\-]", "", text)

    if not text or not re.search(r"\d", text):
        return None

    # Reject values with multiple minus signs.
    if text.count("-") > 1:
        return None

    text = text.replace("-", "")

    if "," in text and "." in text:
        # The rightmost separator is treated as decimal.
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "")
            text = text.replace(",", ".")
        else:
            text = text.replace(",", "")

    elif "," in text:
        parts = text.split(",")

        if len(parts) == 2 and len(parts[1]) == 2:
            text = parts[0] + "." + parts[1]
        else:
            text = "".join(parts)

    elif text.count(".") > 1:
        parts = text.split(".")

        if len(parts[-1]) == 2:
            text = "".join(parts[:-1]) + "." + parts[-1]
        else:
            text = "".join(parts)

    try:
        amount = Decimal(text)

        if negative:
            amount = -amount

        return amount.quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP
        )

    except (InvalidOperation, ValueError):
        return None


# --------------------------------------------------
# 4. Extract fields from OCR text
# --------------------------------------------------

def _extract_fields(text):
    """
    Extract common invoice fields from OCR text.

    This is rule-based extraction, not an OCR model.
    """

    if not isinstance(text, str) or not text.strip():
        return {}

    patterns = {
        "document_id": [
            r"(?:invoice\s*(?:no|number|id)|document\s*id)"
            r"\s*[:#-]?\s*([A-Z0-9/-]+)",
        ],

        "date": [
            r"(?:invoice\s*date|document\s*date|date)"
            r"\s*[:#-]?\s*"
            r"(\d{1,4}[/-]\d{1,2}[/-]\d{1,4})",
        ],

        "amount": [
            r"(?:total\s*amount|grand\s*total|total|amount)"
            r"\s*[:#-]?\s*"
            r"(?:INR|RS\.?|₹|USD|\$)?\s*"
            r"([\d,]+(?:\.\d{1,2})?)",
        ],
    }

    fields = {}

    for field, expressions in patterns.items():
        for pattern in expressions:
            match = re.search(
                pattern,
                text,
                re.IGNORECASE
            )

            if match:
                fields[field] = match.group(1).strip()
                break

    return fields


# --------------------------------------------------
# 5. Read extracted field values
# --------------------------------------------------

def _field_value(extracted_data, field):
    """Support both direct and nested extraction formats."""

    if not isinstance(extracted_data, dict):
        return None

    fields = extracted_data.get(
        "extracted_fields",
        extracted_data
    )

    if not isinstance(fields, dict):
        return None

    value = fields.get(field)

    if isinstance(value, dict):
        value = value.get("value")

    if value is None:
        return None

    return value


# --------------------------------------------------
# 6. Detector result handling
# --------------------------------------------------

def _detector_state(page_results, element):
    """
    Return:
        found: whether the element was detected
        errors: detector errors found on pages

    A detector error is not treated as proof that an
    element is missing.
    """

    found = False
    errors = []

    for page_number, page in enumerate(page_results, start=1):
        if not isinstance(page, dict):
            continue

        result = page.get(element, {})

        if not isinstance(result, dict):
            continue

        if result.get("detected") is True:
            found = True

        error = result.get("error")

        if error:
            errors.append({
                "page": page_number,
                "error": str(error),
            })

    return found, errors


def _add_presence_check(
    checks,
    name,
    found,
    required,
    errors=None
):
    """Add a presence check without hiding detector errors."""

    errors = errors or []

    if found:
        status = "pass"
        details = "Element detected."

    elif errors:
        status = "warning"
        details = (
            "Detection could not be completed. "
            "The element cannot be confirmed as missing."
        )

    elif required:
        status = "fail"
        details = "Required element was not detected."

    else:
        status = "warning"
        details = "Element not detected; optional for this document."

    evidence = None

    if errors:
        evidence = {"detector_errors": errors}

    _add_check(
        checks,
        name,
        status,
        details,
        evidence
    )


# --------------------------------------------------
# 7. Collect QR and barcode payloads
# --------------------------------------------------

def _collect_code_payloads(page_results, element):
    """Collect and deduplicate decoded code payloads."""

    payloads = []

    for page in page_results:
        if not isinstance(page, dict):
            continue

        result = page.get(element, {})

        if not isinstance(result, dict):
            continue

        direct_data = result.get("data")

        if direct_data:
            payloads.append(str(direct_data).strip())

        codes = result.get("codes", [])

        if not isinstance(codes, list):
            continue

        for code in codes:
            if not isinstance(code, dict):
                continue

            data = code.get("data")

            if data:
                payloads.append(str(data).strip())

    return list(dict.fromkeys(
        item for item in payloads if item
    ))


def _parse_qr_payload(payload):
    """
    Parse JSON QR data.

    Only dictionary payloads are supported for
    structured field comparison.
    """

    if not isinstance(payload, str):
        return None

    try:
        parsed = json.loads(payload)

        return parsed if isinstance(parsed, dict) else None

    except (json.JSONDecodeError, TypeError):
        return None


# --------------------------------------------------
# 8. Normalize document IDs
# --------------------------------------------------

def _normalize_document_id(value):
    """Normalize document IDs for comparison."""

    if value is None:
        return None

    value = _safe_string(value)

    if not value:
        return None

    return re.sub(r"\s+", "", value).upper()


# --------------------------------------------------
# 9. Compare printed fields with QR values
# --------------------------------------------------

def _compare_values(field, printed_value, qr_value):
    """Return normalized values and comparison status."""

    if field == "date":
        left = _normalize_date(printed_value)
        right = _normalize_date(qr_value)

    elif field == "amount":
        left = _normalize_amount(printed_value)
        right = _normalize_amount(qr_value)

    else:
        left = _normalize_document_id(printed_value)
        right = _normalize_document_id(qr_value)

    if left is None or right is None:
        return "warning", left, right

    if left == right:
        return "pass", left, right

    return "fail", left, right


def _validate_qr_consistency(
    checks,
    fields,
    parsed_payloads
):
    """Compare printed document fields with all valid QR payloads."""

    comparisons = [
        ("document_id", "Document ID consistency"),
        ("date", "Date consistency"),
        ("amount", "Amount consistency"),
    ]

    for field, check_name in comparisons:
        printed_value = fields.get(field)

        if printed_value is None:
            _add_check(
                checks,
                check_name,
                "warning",
                f"Printed {field} value is unavailable."
            )
            continue

        results = []

        for payload_index, qr_data in enumerate(
            parsed_payloads,
            start=1
        ):
            # Support common key aliases.
            aliases = {
                "document_id": ("document_id", "invoice_id", "invoice_no"),
                "date": ("date", "invoice_date", "document_date"),
                "amount": ("amount", "total_amount", "grand_total", "total"),
            }

            qr_value = next(
                (
                    qr_data[key]
                    for key in aliases[field]
                    if qr_data.get(key) is not None
                ),
                None
            )

            if qr_value is None:
                results.append({
                    "payload": payload_index,
                    "status": "warning",
                    "qr_value": None,
                })
                continue

            status, left, right = _compare_values(
                field,
                printed_value,
                qr_value
            )

            results.append({
                "payload": payload_index,
                "status": status,
                "qr_value": str(qr_value),
                "normalized_printed": str(left),
                "normalized_qr": str(right),
            })

        statuses = [item["status"] for item in results]

        if "fail" in statuses:
            final_status = "fail"
            details = (
                f"At least one QR payload does not match "
                f"the printed {field}."
            )

        elif statuses and all(s == "pass" for s in statuses):
            final_status = "pass"
            details = (
                f"Printed {field} matches all supported QR payloads."
            )

        else:
            final_status = "warning"
            details = (
                f"Could not fully compare printed {field} "
                f"with all QR payloads."
            )

        _add_check(
            checks,
            check_name,
            final_status,
            details,
            {
                "printed_value": str(printed_value),
                "comparisons": results,
            }
        )


# --------------------------------------------------
# 10. Main document validation
# --------------------------------------------------

def validate_document(
    text,
    page_results,
    require_qr=False,
    require_stamp=False,
    require_signature=False,
    extracted_data=None,
    metadata=None,
    require_barcode=False,
):
    """
    Rule-based document validation.

    Checks document readability, visual element presence,
    extracted fields, QR consistency and metadata.

    This function identifies issues and review signals.
    It does not determine document authenticity or fraud.
    """

    checks = []

    # ----------------------------------------------
    # Input normalization
    # ----------------------------------------------

    if text is None:
        normalized = ""

    elif isinstance(text, str):
        normalized = text

    else:
        normalized = str(text)

    if not isinstance(page_results, list):
        page_results = []

        _add_check(
            checks,
            "Page results input",
            "warning",
            "Page results were missing or supplied in an unsupported format."
        )

    valid_pages = [
        page for page in page_results
        if isinstance(page, dict)
    ]

    # ----------------------------------------------
    # 1. OCR text availability
    # ----------------------------------------------

    text_length = len(normalized.strip())

    _add_check(
        checks,
        "Readable text extracted",
        "pass" if text_length >= 20 else "warning",
        (
            f"{text_length} characters extracted. "
            "Low text volume may be normal for image-based documents."
        ),
        {"character_count": text_length}
    )

    # ----------------------------------------------
    # 2. Text availability across pages
    # ----------------------------------------------

    pages_with_text = sum(
        1
        for page in valid_pages
        if len(str(page.get("ocr_text") or "").strip()) >= 5
    )

    page_count = len(page_results)

    _add_check(
        checks,
        "Text available across pages",
        (
            "pass"
            if page_count > 0 and pages_with_text == page_count
            else "warning"
        ),
        f"{pages_with_text} of {page_count} page(s) returned OCR text.",
        {
            "pages_with_text": pages_with_text,
            "total_pages": page_count,
        }
    )

    # ----------------------------------------------
    # 3. QR, barcode, stamp and signature presence
    # ----------------------------------------------

    detector_config = [
        ("qr", "QR code presence", require_qr),
        ("barcode", "Barcode presence", require_barcode),
        ("stamp", "Stamp-like mark presence", require_stamp),
        ("signature", "Signature-like mark presence", require_signature),
    ]

    detector_errors = {}

    for element, check_name, required in detector_config:
        found, errors = _detector_state(
            valid_pages,
            element
        )

        detector_errors[element] = errors

        _add_presence_check(
            checks,
            check_name,
            found,
            required,
            errors
        )

    # ----------------------------------------------
    # 4. Date validation
    # ----------------------------------------------

    text_fields = _extract_fields(normalized)

    extracted_date = _field_value(
        extracted_data,
        "date"
    )

    candidate_date = (
        extracted_date
        if extracted_date is not None
        else text_fields.get("date")
    )

    if candidate_date is not None:
        normalized_date = _normalize_date(candidate_date)

        if normalized_date:
            date_status = "pass"
            date_details = (
                f"Valid date format detected: {normalized_date}."
            )
        else:
            date_status = "warning"
            date_details = (
                "A date value was extracted but could not "
                "be validated using supported formats."
            )

        _add_check(
            checks,
            "Date-like value",
            date_status,
            date_details,
            {"extracted_date": str(candidate_date)}
        )

    else:
        date_found = bool(
            re.search(
                r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
                r"|\d{4}-\d{2}-\d{2})\b",
                normalized
            )
        )

        _add_check(
            checks,
            "Date-like value",
            "warning",
            (
                "A date-like value was found, but no supported "
                "date field could be extracted."
                if date_found
                else "No common date format was found."
            )
        )

    # ----------------------------------------------
    # 5. Select extracted document fields
    # ----------------------------------------------

    fields = {}

    for field in ("document_id", "date", "amount"):
        supplied_value = _field_value(
            extracted_data,
            field
        )

        fields[field] = (
            supplied_value
            if supplied_value is not None
            else text_fields.get(field)
        )

    # ----------------------------------------------
    # 6. QR payload consistency
    # ----------------------------------------------

    qr_payloads = _collect_code_payloads(
        valid_pages,
        "qr"
    )

    parsed_payloads = [
        _parse_qr_payload(payload)
        for payload in qr_payloads
    ]

    parsed_payloads = [
        item
        for item in parsed_payloads
        if item is not None
    ]

    if parsed_payloads:
        _validate_qr_consistency(
            checks,
            fields,
            parsed_payloads
        )

        _add_check(
            checks,
            "QR data consistency",
            "pass",
            (
                f"{len(parsed_payloads)} supported JSON QR "
                "payload(s) were available for comparison."
            ),
            {"payload_count": len(parsed_payloads)}
        )

    elif detector_errors.get("qr"):
        _add_check(
            checks,
            "QR data consistency",
            "warning",
            "QR detector errors prevented reliable QR data validation.",
            {"detector_errors": detector_errors["qr"]}
        )

    elif qr_payloads:
        _add_check(
            checks,
            "QR data consistency",
            "warning",
            (
                "QR data was decoded, but no supported JSON "
                "payload was available for field comparison."
            ),
            {"payload_count": len(qr_payloads)}
        )

    else:
        _add_check(
            checks,
            "QR data consistency",
            "warning",
            "No QR payload was available for consistency checks."
        )

    # ----------------------------------------------
    # 7. PDF metadata review
    # ----------------------------------------------

    if metadata is not None:
        if not isinstance(metadata, dict):
            _add_check(
                checks,
                "PDF metadata review",
                "warning",
                "Metadata was supplied in an unsupported format."
            )

        else:
            suspicious = metadata.get("suspicious", False)

            details = metadata.get(
                "details",
                "Metadata review completed."
            )

            _add_check(
                checks,
                "PDF metadata review",
                "warning" if suspicious else "pass",
                str(details),
                {
                    "suspicious": bool(suspicious)
                }
            )

    return {"checks": checks}
