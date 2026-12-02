"""Cross-field consistency checks. Each returns VerificationChecks with evidence.

How to read ``status``:
    MISMATCH      inconsistency: two pieces of information contradict each other
    MISSING       something expected is absent
    UNREADABLE    could not be read, so nothing is concluded
    NEEDS_REVIEW  a weak indicator that a person should look at
None of them is a statement about authenticity or fraud.
"""

from __future__ import annotations

import json
import re
from datetime import date
from decimal import Decimal
from typing import Any

from config.document_fields import fields_for, spec_for
from modules.document_intelligence.label_extraction import MIN_OCR_CONFIDENCE, blank_fields, read_labels
from modules.document_intelligence.table_extraction import row_mismatch
from modules.verification.detections import failed
from schemas.common import CheckStatus, FindingSeverity
from schemas.extraction import ExtractionResult
from schemas.verification import DetectionResult, ForensicMetadata, VerificationCheck
from utils.values import canonical_value, contains_text, field_key, parse_amount, parse_date

PASS, MISMATCH, MISSING = CheckStatus.PASS, CheckStatus.MISMATCH, CheckStatus.MISSING
UNREADABLE, REVIEW, NA = CheckStatus.UNREADABLE, CheckStatus.NEEDS_REVIEW, CheckStatus.NOT_APPLICABLE
_SEVERITY = {PASS: FindingSeverity.INFO, NA: FindingSeverity.INFO, REVIEW: FindingSeverity.LOW,
             UNREADABLE: FindingSeverity.MEDIUM, MISSING: FindingSeverity.MEDIUM, MISMATCH: FindingSeverity.HIGH}


def _check(rule: str, name: str, status: CheckStatus, description: str, page: int | None = None,
           /, **evidence: Any) -> VerificationCheck:
    return VerificationCheck(check_name=name, rule_id=rule, status=status, severity=_SEVERITY[status],
                             description=description, page_number=page, evidence=evidence)


def _field_evidence(extraction: ExtractionResult, name: str) -> dict[str, Any]:
    field = extraction.extracted_fields[name]
    return {"field": name, "value": field.value, "page": field.page_number,
            "text": [e.text for e in field.evidence], "needs_review": field.needs_review}


def check_text(extraction: ExtractionResult) -> list[VerificationCheck]:
    """Was there text to work with, and how sure was the OCR engine?"""
    if not any(p.text.strip() for p in extraction.pages):
        return [_check("document_text_unreadable", "Readable text", UNREADABLE,
                       "No text could be read, so content checks could not run.",
                       engines=[p.ocr_engine for p in extraction.pages])]
    scores = [b.confidence for p in extraction.pages for b in p.text_blocks if b.confidence is not None]
    mean = round(sum(scores) / len(scores), 3) if scores else None
    low = mean is not None and mean < MIN_OCR_CONFIDENCE
    return [_check("ocr_confidence_low", "OCR confidence", REVIEW if low else PASS if scores else NA,
                   "Average OCR confidence is low; values may be misread." if low else
                   "Average OCR confidence is acceptable." if scores else
                   "The text source reports no confidence.", mean_confidence=mean, threshold=MIN_OCR_CONFIDENCE)]


def check_document_type(extraction: ExtractionResult) -> list[VerificationCheck]:
    if fields_for(extraction.document_type):
        return []
    return [_check("document_type_unknown", "Document type", REVIEW,
                   "The document type was not recognised, so type-specific checks did not run.",
                   document_type=extraction.document_type.value)]


def check_required_fields(extraction: ExtractionResult) -> list[VerificationCheck]:
    out = []
    blanks = blank_fields(extraction.pages, extraction.document_type)
    missing_unlocated = []
    for spec in fields_for(extraction.document_type):
        if not spec.required or spec.name in extraction.extracted_fields:
            continue
        if spec.name in blanks:
            span = blanks[spec.name]
            out.append(_check("required_field_missing", f"Required field: {spec.name}", MISSING,
                              f"The label for '{spec.name}' is printed without a value.", span.page_number,
                              field=spec.name, label=span.text))
        else:
            missing_unlocated.append(spec.name)
    if missing_unlocated:
        # Different wording or layout is a likely cause, so this is weaker than a blank value.
        out.append(_check("required_field_not_located", "Fields not located", REVIEW,
                          "These usual fields were not found. They may be absent, unreadable or labelled differently.",
                          fields=missing_unlocated))
    return out or [_check("required_field_missing", "Required fields", PASS, "All required fields have a value.")]


def check_field_quality(extraction: ExtractionResult) -> list[VerificationCheck]:
    """Values that were extracted but could not be supported or parsed."""
    weak = [n for n, f in extraction.extracted_fields.items()
            if f.needs_review and not _invalid_date(extraction, n)]
    if not weak:
        return []
    return [_check("field_needs_review", "Uncertain fields", REVIEW,
                   "These values are uncertain (weak evidence, low OCR confidence or unusual format).",
                   fields=[_field_evidence(extraction, n) for n in weak])]


def _invalid_date(extraction: ExtractionResult, name: str) -> bool:
    spec = spec_for(extraction.document_type, name)
    value = str(extraction.extracted_fields[name].value)
    # Only numeric dates: free text such as "upon completion" is not an invalid date.
    return bool(spec and spec.kind == "date" and parse_date(value) is None
                and re.fullmatch(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", value.strip()))


_DATE_ORDER = (("start_date", "end_date"), ("issue_date", "expiry_date"), ("date_of_birth", "issue_date"))


def check_dates(extraction: ExtractionResult) -> list[VerificationCheck]:
    rule, out = "cross_field_date_mismatch", []
    fields = extraction.extracted_fields
    specs = [s for s in fields_for(extraction.document_type) if s.kind == "date"]
    parsed = {s.name: d for s in specs if s.name in fields and (d := parse_date(fields[s.name].value))}

    for spec in specs:
        if spec.name in fields and _invalid_date(extraction, spec.name):
            out.append(_check("invalid_date", f"Valid date: {spec.name}", MISMATCH,
                              f"The printed value for '{spec.name}' is not a possible calendar date.",
                              fields[spec.name].page_number, **_field_evidence(extraction, spec.name)))

    # The same date printed in several places, e.g. in a summary and "Clause 2 - Start Date".
    pairs = read_labels(extraction.pages, extraction.document_type)
    for spec in specs:
        # Generic one-word labels ("date") would pair unrelated dates.
        keys = [k for label in spec.labels if "_" in (k := field_key(label))]
        same = [p for p in pairs if any(p.key == k or p.key.endswith("_" + k) for k in keys) and parse_date(p.value)]
        values = {parse_date(p.value) for p in same}
        if len(values) > 1:
            out.append(_check(rule, f"Repeated date: {spec.name}", MISMATCH,
                              f"'{spec.name}' is printed with different values.", same[0].segment.page,
                              occurrences=[{"label": p.label, "value": p.value, "page": p.segment.page} for p in same]))

    compared = False
    for first, second in _DATE_ORDER:
        if first in parsed and second in parsed:
            compared = True
            if parsed[first] > parsed[second]:  # ISO strings order like dates
                out.append(_check(rule, f"Date order: {first} / {second}", MISMATCH,
                                  f"'{first}' is later than '{second}'.", fields[first].page_number,
                                  first=_field_evidence(extraction, first), second=_field_evidence(extraction, second)))
    return out or [_check(rule, "Date consistency", PASS if compared else NA,
                          "Dates are consistent." if compared else "There are no related dates to compare.")]


def _amount(value: Any) -> Decimal | None:
    parsed = parse_amount(value)
    return Decimal(parsed) if parsed else None


def check_arithmetic(extraction: ExtractionResult) -> list[VerificationCheck]:
    rule, name = "arithmetic_mismatch", "Arithmetic"
    fields = extraction.extracted_fields

    def get(field: str) -> Decimal | None:
        return _amount(fields[field].value) if field in fields else None

    def items(field: str) -> list[Decimal] | None:
        value = fields[field].value if field in fields else None
        if not isinstance(value, list):
            return None
        amounts = [_amount(i.get("value") if isinstance(i, dict) else i) for i in value]
        return None if not amounts or None in amounts else amounts

    def compare(title: str, parts: dict[str, Decimal], total_name: str, total: Decimal) -> VerificationCheck:
        ok = abs(sum(parts.values()) - total) <= Decimal("0.01")  # printed cents
        used = ("subject_marks", "line_items", "subtotal_amount", "tax_amount", "discount_amount", total_name)
        uncertain = [n for n in used if n in fields and fields[n].needs_review]
        if not ok and uncertain:  # a misread digit is a likelier cause than a wrong document
            return _check(rule, title, REVIEW, f"The components do not add up to the printed {total_name}, but some "
                          "values are uncertain; check them against the image.", fields[total_name].page_number,
                          components={k: str(v) for k, v in parts.items()}, printed=str(total), uncertain=uncertain)
        return _check(rule, title, PASS if ok else MISMATCH,
                      f"The components {'add' if ok else 'do not add'} up to the printed {total_name}.",
                      fields[total_name].page_number, components={k: str(v) for k, v in parts.items()},
                      computed=str(sum(parts.values())), printed=str(total),
                      total=_field_evidence(extraction, total_name))

    checks = []
    if (marks := items("subject_marks")) and len(marks) > 1 and (total := get("printed_total")) is not None:
        labels = [i["label"] for i in fields["subject_marks"].value]
        checks.append(compare("Marks total", {f"{n}. {la}": m for n, (la, m) in enumerate(zip(labels, marks), 1)},
                              "printed_total", total))
    lines, subtotal, total = items("line_items"), get("subtotal_amount"), get("total_amount")
    labelled = {f"{n}. {i['label']}": a for n, (i, a) in
                enumerate(zip(fields["line_items"].value, lines), 1)} if lines else {}
    if lines and subtotal is not None:
        checks.append(compare("Subtotal", labelled, "subtotal_amount", subtotal))
    if total is not None and (subtotal is not None or lines):
        parts = {"subtotal": subtotal} if subtotal is not None else dict(labelled)
        if (tax := get("tax_amount")) is not None:
            parts["tax"] = tax
        if (discount := get("discount_amount")) is not None:
            parts["discount"] = -abs(discount)
        if len(parts) > 1:  # one line item alone says nothing about the total
            checks.append(compare("Invoice total", parts, "total_amount", total))
    checks.extend(_line_item_checks(extraction))
    return checks or [_check(rule, name, NA, "There are no itemised amounts and total to compare.")]


def _line_item_checks(extraction: ExtractionResult) -> list[VerificationCheck]:
    """Item rows whose printed quantity x unit price differs from their printed amount.

    Only rows read from the table layout count; a language model never supplies these values.
    """
    field = extraction.extracted_fields.get("line_items")
    if field is None or field.extraction_method != "table_layout" or not isinstance(field.value, list):
        return []
    out = []
    for number, item in enumerate(field.value, start=1):
        if not (wrong := row_mismatch(item)):
            continue
        quantity, price, amount = wrong
        evidence = dict(label=item.get("label"), quantity=item.get("quantity"), unit_price=item.get("unit_price"),
                        printed=item.get("value"), computed=str(quantity * price))
        title = f"Line item {number}"
        if field.needs_review:  # unattributed cells: a misread digit is the likelier cause
            out.append(_check("arithmetic_mismatch", title, REVIEW,
                              f"Quantity x unit price does not equal the printed amount in row {number}, but the "
                              "table is uncertain; check the row against the image.", field.page_number, **evidence))
        else:
            out.append(_check("arithmetic_mismatch", title, MISMATCH,
                              f"Quantity x unit price does not equal the printed amount in row {number}.",
                              field.page_number, **evidence))
    return out


def check_expiry(extraction: ExtractionResult, today: date) -> list[VerificationCheck]:
    field = extraction.extracted_fields.get("expiry_date")
    expiry = parse_date(field.value) if field else None
    if not expiry:
        return [_check("document_expired", "Expiry date", NA, "No readable expiry date.")]
    expired = date.fromisoformat(expiry) < today
    return [_check("document_expired", "Expiry date", MISMATCH if expired else PASS,
                   f"The document expired on {expiry}." if expired else "The expiry date has not passed.",
                   field.page_number, reference_date=today.isoformat(), **_field_evidence(extraction, "expiry_date"))]


def _payload(text: str) -> dict[str, str] | None:
    """Key/value content of a QR code (JSON object or "key: value" lines), else None."""
    try:
        data = json.loads(text)
    except ValueError:
        pairs = [line.partition(":") for line in re.split(r"[\n;|]", text) if ":" in line and "://" not in line]
        data = {k.strip(): v.strip() for k, _, v in pairs}
    if not isinstance(data, dict):
        return None
    flat = {str(k): str(v) for k, v in data.items() if isinstance(v, (str, int, float)) and str(v).strip()}
    return flat or None


def _payload_kind(key: str) -> str:
    words = set(field_key(key).split("_"))
    for kind, hints in (("date", {"date", "dob", "issued", "expiry"}), ("amount", {"amount", "total", "price"}),
                        ("name", {"name", "recipient", "holder", "student", "applicant"}),
                        ("id", {"id", "number", "no", "document", "ref", "reference"})):
        if words & hints:
            return kind
    return "text"


def check_qr_payload(extraction: ExtractionResult, detections: list[DetectionResult]) -> list[VerificationCheck]:
    codes = [d for d in detections if d.element == "qr" and d.detected]
    if not codes:
        return [_check("qr_data_mismatch", "QR content", NA, "No QR code was detected; this is not a finding by itself.")]
    out = []
    for code in codes:
        payload = _payload(code.decoded_data) if code.decoded_data else None
        if code.decoded_data is None:
            out.append(_check("qr_unreadable", "QR content", UNREADABLE, "A QR code is present but could not be decoded.",
                              code.page_number))
            continue
        if payload is None:
            out.append(_check("qr_data_mismatch", "QR content", NA, "The QR code holds no key/value data to compare.",
                              code.page_number, qr_content=code.decoded_data[:500]))
            continue
        differences, matched, unclear, elsewhere = [], [], [], []
        for key, value in payload.items():
            kind = _payload_kind(key)
            same_kind = {s.name: extraction.extracted_fields[s.name].value
                         for s in fields_for(extraction.document_type)
                         if s.kind == kind and s.name in extraction.extracted_fields}
            exact = field_key(key)
            # Prefer the field of the same name ("expiry_date"), else any field of that kind.
            candidates = {exact: same_kind[exact]} if exact in same_kind else same_kind
            name = f"x_{kind}"  # canonical_value parses by kind word in the field name
            if any(canonical_value(name, value) == canonical_value(name, v) for v in candidates.values()):
                matched.append(key)
            elif kind == "text" or not candidates:
                # Nothing of this kind was extracted; the printed text is all there is to compare.
                (matched if contains_text(extraction.raw_text, value) else unclear).append(key)
            # Documents name several people, so a different printed name may be legitimate.
            elif kind == "name" and contains_text(extraction.raw_text, value):
                elsewhere.append(key)
            else:
                differences.append({"key": key, "qr_value": value, "document_values": candidates})
        status = MISMATCH if differences else REVIEW if elsewhere or (unclear and not matched) else PASS
        out.append(_check(
            "qr_data_mismatch", "QR content", status,
            {MISMATCH: "QR data differs from the values printed on the document.",
             REVIEW: "QR data could not be matched to a specific field.",
             PASS: "The comparable QR data matches the document. This does not establish who issued it."}[status],
            code.page_number, differences=differences, matched=matched, not_compared=unclear, printed_elsewhere=elsewhere))
    return out


def check_barcode(extraction: ExtractionResult, detections: list[DetectionResult]) -> list[VerificationCheck]:
    def bare(value: Any) -> str:
        return re.sub(r"[^A-Z0-9]", "", str(value).upper())

    ids = {s.name: extraction.extracted_fields[s.name].value for s in fields_for(extraction.document_type)
           if s.kind == "id" and s.name in extraction.extracted_fields}
    out = []
    for code in detections:
        if code.element != "barcode" or not code.decoded_data:
            continue
        match = any(bare(v) == bare(code.decoded_data) for v in ids.values())
        # Barcodes often carry unrelated numbers, so a difference is only worth a look.
        out.append(_check("barcode_differs", "Barcode content", PASS if match else REVIEW if ids else NA,
                          "The barcode matches a document number." if match else
                          "The barcode differs from the printed document numbers; it may hold something else.",
                          code.page_number, barcode=code.decoded_data, document_values=ids))
    return out


def check_expected_elements(detections: list[DetectionResult], expected: set[str]) -> list[VerificationCheck]:
    """Only elements the user declared as expected can be missing."""
    out = []
    for element in sorted(expected):
        found = [d for d in detections if d.element == element and d.detected]
        # A crashed detector, or no result at all, is "not checked" and never "missing".
        unchecked = not [d for d in detections if d.element == element] or any(
            d.element == element and failed(d) for d in detections)
        if not found and unchecked:
            rule, status, text = f"required_{element}_unreadable", UNREADABLE, (
                f"The expected {element} could not be checked because detection failed.")
        elif not found:
            rule, status, text = f"required_{element}_not_detected", MISSING, f"An expected {element} was not detected."
        elif element in ("qr", "barcode") and not any(d.decoded_data for d in found):
            rule, status, text = f"required_{element}_unreadable", UNREADABLE, f"The expected {element} could not be decoded."
        else:
            rule, status, text = f"required_{element}_not_detected", PASS, (
                f"A {element} was detected. Presence does not establish authenticity.")
        out.append(_check(rule, f"Expected {element}", status, text, found[0].page_number if found else None))
    return out


def check_metadata(forensics: ForensicMetadata) -> list[VerificationCheck]:
    if not forensics.metadata_available and not forensics.indicators:
        return [_check("metadata_review_indicator", "File metadata", NA, "The file has no document metadata.")]
    status = REVIEW if forensics.indicators else PASS
    return [_check("metadata_review_indicator", "File metadata", status,
                   "Unusual metadata. Ordinary software can cause this; it is not proof of tampering."
                   if forensics.indicators else "No unusual metadata was found.", indicators=forensics.indicators)]
