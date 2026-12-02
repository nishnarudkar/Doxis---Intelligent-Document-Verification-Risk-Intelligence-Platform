
import json
import re
from datetime import datetime


def _add_check(checks, name, status, details, evidence=None):
    check = {
        "name": name,
        "status": status,
        "details": details,
    }
    if evidence is not None:
        check["evidence"] = evidence
    checks.append(check)


def _get_nested(data, *keys, default=None):
    current = data
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
    return default if current is None else current


def _normalize_date(value):
    if value is None:
        return None

    value = str(value).strip()
    formats = (
        "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y",
        "%d-%m-%Y", "%d/%m/%y", "%d-%m-%y"
    )

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            continue

    return None


def _normalize_amount(value):
    if value is None:
        return None

    cleaned = re.sub(r"[^\d.\-]", "", str(value).replace(",", ""))
    try:
        return round(float(cleaned), 2)
    except (ValueError, TypeError):
        return None


def _extract_fields(text):
    """Extract common invoice fields from OCR text."""
    patterns = {
        "document_id": [
            r"(?:invoice\s*(?:no|number|id)|document\s*id)\s*[:#-]?\s*([A-Z0-9/-]+)",
        ],
        "date": [
            r"(?:invoice\s*date|document\s*date|date)\s*[:#-]?\s*(\d{1,4}[/-]\d{1,2}[/-]\d{1,4})",
        ],
        "amount": [
            r"(?:total\s*amount|grand\s*total|total|amount)\s*[:#-]?\s*(?:INR|RS\.?|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
        ],
    }

    fields = {}

    for field, expressions in patterns.items():
        for pattern in expressions:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                fields[field] = match.group(1).strip()
                break

    return fields


def _field_value(extracted_data, field):
    if not isinstance(extracted_data, dict):
        return None

    fields = extracted_data.get("extracted_fields", extracted_data)

    if not isinstance(fields, dict):
        return None

    value = fields.get(field)

    if isinstance(value, dict):
        return value.get("value")

    return value


def _collect_qr_payloads(page_results):
    payloads = []

    for page in page_results:
        qr = page.get("qr", {})
        if not isinstance(qr, dict):
            continue

        direct_data = qr.get("data")
        if direct_data:
            payloads.append(str(direct_data))

        for code in qr.get("codes", []):
            if isinstance(code, dict) and code.get("data"):
                payloads.append(str(code["data"]))

    return list(dict.fromkeys(payloads))


def _parse_qr_payload(payload):
    try:
        parsed = json.loads(payload)
        return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, TypeError):
        return None


def validate_document(
    text,
    page_results,
    require_qr=False,
    require_stamp=False,
    require_signature=False,
    extracted_data=None,
    metadata=None,
):
    """
    Rule-based document validation.

    This function identifies inconsistencies and missing evidence.
    It does not determine document authenticity.
    """

    checks = []
    normalized = text or ""
    page_results = page_results or []

    if not isinstance(normalized, str):
        normalized = str(normalized)

    # 1. OCR text availability
    text_length = len(normalized.strip())

    _add_check(
        checks,
        "Readable text extracted",
        "pass" if text_length >= 20 else "warning",
        f"{text_length} characters extracted. Low text volume may be normal for image-based documents."
    )

    # 2. Text availability across pages
    pages_with_text = sum(
        1 for page in page_results
        if isinstance(page, dict)
        and len(str(page.get("ocr_text") or "").strip()) >= 5
    )

    page_count = len(page_results)

    _add_check(
        checks,
        "Text available across pages",
        "pass" if page_count > 0 and pages_with_text == page_count else "warning",
        f"{pages_with_text} of {page_count} page(s) returned OCR text."
    )

    # 3. QR, stamp and signature presence
    qr_found = any(
        _get_nested(page, "qr", "detected", default=False)
        for page in page_results
    )

    stamp_found = any(
        _get_nested(page, "stamp", "detected", default=False)
        for page in page_results
    )

    signature_found = any(
        _get_nested(page, "signature", "detected", default=False)
        for page in page_results
    )

    for name, required, found in [
        ("QR code presence", require_qr, qr_found),
        ("Stamp-like mark presence", require_stamp, stamp_found),
        ("Signature-like mark presence", require_signature, signature_found),
    ]:
        status = "pass" if found else ("fail" if required else "warning")

        details = (
            "Detected."
            if found
            else "Required element was not detected."
            if required
            else "Not detected; optional for this document."
        )

        _add_check(checks, name, status, details)

    # 4. Date-like value
    date_pattern = (
        r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
        r"|\d{4}-\d{2}-\d{2})\b"
    )

    date_found = bool(re.search(date_pattern, normalized))

    _add_check(
        checks,
        "Date-like value",
        "pass" if date_found else "warning",
        "A date-like value was found."
        if date_found else "No common date format was found."
    )

    # 5. Extract fields from OCR text and optional extraction pipeline
    text_fields = _extract_fields(normalized)

    fields = {}
    for field in ("document_id", "date", "amount"):
        supplied_value = _field_value(extracted_data, field)
        fields[field] = supplied_value if supplied_value is not None else text_fields.get(field)

    # 6. QR payload consistency
    qr_payloads = _collect_qr_payloads(page_results)
    parsed_payloads = [
        _parse_qr_payload(payload)
        for payload in qr_payloads
    ]
    parsed_payloads = [item for item in parsed_payloads if item is not None]

    if parsed_payloads:
        qr_data = parsed_payloads[0]

        comparisons = [
            ("document_id", "Document ID consistency"),
            ("date", "Date consistency"),
            ("amount", "Amount consistency"),
        ]

        for field, check_name in comparisons:
            printed_value = fields.get(field)
            qr_value = qr_data.get(field)

            if printed_value is None or qr_value is None:
                _add_check(
                    checks,
                    check_name,
                    "warning",
                    f"Cannot compare {field}: printed or QR value is missing."
                )
                continue

            if field == "date":
                left = _normalize_date(printed_value)
                right = _normalize_date(qr_value)
            elif field == "amount":
                left = _normalize_amount(printed_value)
                right = _normalize_amount(qr_value)
            else:
                left = str(printed_value).strip().upper()
                right = str(qr_value).strip().upper()

            if left is None or right is None:
                status = "warning"
                details = f"Could not normalize {field} values for comparison."
            elif left == right:
                status = "pass"
                details = f"Printed and QR {field} values match."
            else:
                status = "fail"
                details = f"Printed value '{printed_value}' does not match QR value '{qr_value}'."

            _add_check(
                checks,
                check_name,
                status,
                details,
                {"printed_value": str(printed_value), "qr_value": str(qr_value)}
            )

    elif qr_found:
        _add_check(
            checks,
            "QR data consistency",
            "warning",
            "QR detected, but no supported JSON payload was available for comparison."
        )
    else:
        _add_check(
            checks,
            "QR data consistency",
            "warning",
            "No QR payload available for consistency checks."
        )

    # 7. Optional PDF metadata checks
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
            details = metadata.get("details", "Metadata review completed.")

            _add_check(
                checks,
                "PDF metadata review",
                "warning" if suspicious else "pass",
                str(details)
            )

    return {"checks": checks}
