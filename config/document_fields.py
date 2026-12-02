"""Field definitions per document type. Labels are what documents commonly print.

Used by rule extraction, the LLM prompt and the consistency checks. Add labels here
rather than in code. Order matters: the first label found on the document wins, so
list specific labels before generic ones.
"""

from __future__ import annotations

from dataclasses import dataclass

from schemas.common import DocumentType


@dataclass(frozen=True)
class FieldSpec:
    name: str
    kind: str                  # text | name | id | date | amount
    labels: tuple[str, ...]
    required: bool = True


def _f(name: str, kind: str, *labels: str, required: bool = True) -> FieldSpec:
    return FieldSpec(name, kind, labels, required)


DOCUMENT_FIELDS: dict[DocumentType, tuple[FieldSpec, ...]] = {
    DocumentType.INVOICE: (
        _f("invoice_number", "id", "invoice number", "invoice no", "invoice id", "bill number", "bill no",
           "reference number"),
        _f("invoice_date", "date", "invoice date", "date of issue", "bill date", "issue date", "date"),
        # The issuer is usually a heading without a label, so rules often cannot locate it.
        _f("issuer_name", "name", "issuer", "seller", "vendor", "supplier", "from", required=False),
        _f("recipient_name", "name", "bill to", "billed to", "customer", "customer name", "recipient", "buyer",
           "name parties", "name"),
        _f("subtotal_amount", "amount", "subtotal", "sub total", required=False),
        _f("tax_amount", "amount", "tax", "gst", "vat", "tax amount", "total tax", required=False),
        _f("discount_amount", "amount", "discount", required=False),
        # Receipts print the payable total under many names; specific ones come before the bare "total",
        # which on receipts also heads the GST summary table.
        _f("total_amount", "amount", "total amount", "grand total", "amount due", "total due", "invoice total",
           "total amount payable", "total amt payable", "total payable", "amount payable", "total inclusive gst",
           "total incl gst", "total amt incl gst", "total sales inclusive of gst", "total sales inclusive gst",
           "total inclusive of gst", "total including tax", "total incl tax", "total"),
        _f("currency", "text", "currency", required=False),
    ),
    DocumentType.CERTIFICATE: (
        _f("certificate_number", "id", "certificate number", "certificate no", "certificate id", "reference number"),
        _f("issue_date", "date", "issue date", "date of issue", "issued on", "date"),
        _f("issuer_name", "name", "issuer", "issued by", "institution", required=False),
        _f("recipient_name", "name", "recipient", "awarded to", "name of recipient", "name parties", "name"),
        _f("course_name", "text", "course", "course name", "programme", "program"),
    ),
    DocumentType.RENTAL_AGREEMENT: (
        _f("agreement_number", "id", "agreement number", "agreement no", "reference number"),
        _f("agreement_date", "date", "agreement date", "date of agreement", "date"),
        _f("landlord_name", "name", "landlord", "lessor", "landlord name"),
        _f("tenant_name", "name", "tenant", "lessee", "tenant name"),
        _f("monthly_rent", "amount", "monthly rent", "rent"),
        _f("property_address", "text", "property address", "premises", "address"),
        _f("start_date", "date", "start date", "commencement date", "lease start date"),
        _f("end_date", "date", "end date", "expiry date", "lease end date"),
    ),
    DocumentType.APPLICATION: (
        _f("application_id", "id", "application id", "application number", "application no", "reference number"),
        _f("application_date", "date", "application date", "date of application", "date"),
        _f("applicant_name", "name", "applicant", "applicant name", "name of applicant", "full name", "name parties"),
        _f("email", "text", "email", "e mail", "email address"),
        _f("requested_service", "text", "requested service", "service requested", "purpose"),
        _f("date_of_birth", "date", "date of birth", "dob", required=False),
    ),
    DocumentType.ACADEMIC_MARKSHEET: (
        _f("marksheet_number", "id", "marksheet number", "marksheet no", "statement number", "reference number"),
        _f("student_name", "name", "student name", "name of student", "candidate name", "name parties", "name"),
        _f("student_id", "id", "student id", "roll number", "roll no", "enrolment number", "registration number"),
        _f("programme", "text", "programme", "program", "course"),
        _f("exam_date", "date", "exam date", "examination date", "date of examination", "date"),
        _f("printed_total", "amount", "printed total", "total marks", "marks obtained", "grand total", "total",
           required=False),
        _f("result", "text", "result"),
    ),
    DocumentType.IDENTITY_DOCUMENT: (
        _f("document_id", "id", "document id", "document number", "id number", "card number", "passport number",
           "licence number", "reference number"),
        _f("full_name", "name", "full name", "name", "name parties"),
        _f("date_of_birth", "date", "date of birth", "dob", "birth date"),
        _f("issue_date", "date", "issue date", "date of issue"),
        _f("expiry_date", "date", "expiry date", "date of expiry", "valid until", "expires"),
        _f("address", "text", "address", required=False),
    ),
}


def fields_for(document_type: DocumentType) -> tuple[FieldSpec, ...]:
    return DOCUMENT_FIELDS.get(document_type, ())


def spec_for(document_type: DocumentType, name: str) -> FieldSpec | None:
    return next((s for s in fields_for(document_type) if s.name == name), None)


# Unmatched numeric labels that are never subject marks or invoice line items.
NON_ITEM_WORDS = frozenset({
    "age", "class", "credits", "fax", "id", "maximum", "max", "mobile", "no", "number", "page", "percentage",
    "phone", "pin", "qty", "quantity", "rank", "roll", "semester", "tel", "total", "year", "zip", "balance", "paid",
})
