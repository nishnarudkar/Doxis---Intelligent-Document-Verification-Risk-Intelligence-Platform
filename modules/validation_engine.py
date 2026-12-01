import re

def validate_document(text, page_results, require_qr=False, require_stamp=False, require_signature=False):
    checks = []
    normalized = text or ""

    checks.append({
        "name": "Readable text extracted",
        "status": "pass" if len(normalized.strip()) >= 20 else "warning",
        "details": f"{len(normalized.strip())} characters extracted. Low text volume may be normal for image-only or graphic documents."
    })

    page_count = len(page_results)
    pages_with_text = sum(1 for p in page_results if len(p["ocr_text"].strip()) >= 5)
    checks.append({
        "name": "Text available across pages",
        "status": "pass" if pages_with_text == page_count else "warning",
        "details": f"{pages_with_text} of {page_count} page(s) returned text."
    })

    qr_found = any(p["qr"]["detected"] for p in page_results)
    stamp_found = any(p["stamp"]["detected"] for p in page_results)
    signature_found = any(p["signature"]["detected"] for p in page_results)

    for name, required, found in [
        ("QR code presence", require_qr, qr_found),
        ("Stamp-like mark presence", require_stamp, stamp_found),
        ("Signature-like mark presence", require_signature, signature_found),
    ]:
        status = "pass" if found else ("fail" if required else "warning")
        details = ("Detected." if found else
                   "Expected but not detected." if required else
                   "Not detected; this is not treated as a failure unless required.")
        checks.append({"name": name, "status": status, "details": details})

    # Simple date-like token check; deliberately not a document authenticity check.
    date_pattern = r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b"
    date_found = bool(re.search(date_pattern, normalized))
    checks.append({
        "name": "Date-like value",
        "status": "pass" if date_found else "warning",
        "details": "At least one date-like string was found." if date_found else "No common date pattern was found; some document types may not contain dates."
    })

    return {"checks": checks}
