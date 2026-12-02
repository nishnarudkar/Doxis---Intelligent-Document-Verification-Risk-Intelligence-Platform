"""Lightweight document-type classification using transparent keyword signals."""

import re
from enum import Enum

from config.document_fields import fields_for
from modules.document_intelligence.label_extraction import page_segments
from schemas.common import DocumentType
from schemas.extraction import PageExtraction

# Whole-phrase signals that are characteristic of one type. Phrases shared by several
# types ("date of birth" is on applications and identity documents) do not belong here.
_KEYWORDS = {
    DocumentType.INVOICE: ("invoice", "bill to", "subtotal", "tax invoice", "amount due", "invoice no",
                           "invoice number", "grand total"),
    DocumentType.RENTAL_AGREEMENT: ("rental agreement", "lease agreement", "rent agreement", "monthly rent", "tenant",
                                    "landlord", "lessor", "lessee", "security deposit"),
    DocumentType.CERTIFICATE: ("certificate", "certify that", "awarded to", "hereby certifies", "certificate number"),
    DocumentType.APPLICATION: ("application form", "applicant", "application number", "application id",
                               "application date", "requested service"),
    DocumentType.ACADEMIC_MARKSHEET: ("marksheet", "mark sheet", "statement of marks", "grade card", "transcript",
                                      "marks obtained", "total marks", "semester", "roll number", "student id"),
    DocumentType.IDENTITY_DOCUMENT: ("identity card", "identity document", "id card", "passport", "driving licence",
                                     "driver license", "date of expiry", "expiry date", "nationality", "document id",
                                     "place of birth"),
}
_PATTERNS = {kind: [re.compile(rf"(?<!\w){re.escape(k)}(?!\w)") for k in keywords]
             for kind, keywords in _KEYWORDS.items()}


TITLE_CHARS = 200


def classify_document(text: str) -> tuple[DocumentType, float, list[str]]:
    """Return (type, heuristic signal strength, warnings). The strength is not a probability."""
    normalized = re.sub(r"\s+", " ", (text or "").lower())
    scores = {kind: sum(1 for p in patterns if p.search(normalized)) for kind, patterns in _PATTERNS.items()}
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return DocumentType.GENERAL, 0.35, ["No strong document-type keyword pattern was found."]
    # One incidental phrase in a long text ("... certify that ...") does not name the document.
    # A single signal counts only where titles are printed.
    if scores[best] == 1 and not any(p.search(normalized[:TITLE_CHARS]) for p in _PATTERNS[best]):
        return DocumentType.GENERAL, 0.35, ["Only one weak document-type signal was found, outside the title."]
    total = sum(scores.values())
    confidence = min(0.90, 0.50 + 0.10 * scores[best] + 0.05 * (scores[best] / max(total, 1)))
    warnings = []
    if list(scores.values()).count(scores[best]) > 1:
        warnings.append("Document type is ambiguous; review the classification.")
        confidence = min(confidence, 0.55)
    return best, round(confidence, 3), warnings


class DocumentScope(str, Enum):
    """What Doxis can do with a document. Not a document type."""
    SUPPORTED = "supported"        # one of the six types with type-specific fields and checks
    GENERIC_FORM = "generic_form"  # looks like a form, but not one of the six types
    UNKNOWN = "unknown"            # nothing recognised


# Chosen on the FUNSD training split; see docs/PIPELINE.md for the held-out result.
MIN_FORM_LABELS = 5


def document_scope(document_type: DocumentType, pages: list[PageExtraction]) -> DocumentScope:
    """A form is recognised by many short "Label:" / "Label ____" entries, whatever its subject."""
    if fields_for(document_type):
        return DocumentScope.SUPPORTED
    labels = sum(bool(_FORM_LABEL.match(s.text)) for page in pages for s in page_segments(page))
    return DocumentScope.GENERIC_FORM if labels >= MIN_FORM_LABELS else DocumentScope.UNKNOWN


# One to six words, then a colon or a blank line to fill in. Not times, not sentences.
_FORM_LABEL = re.compile(r"^[^\W\d_][\w./&()'#-]*(?:\s+[\w./&()'#-]+){0,5}\s*(?::(?!//)|_{3,}|\.{4,})")
