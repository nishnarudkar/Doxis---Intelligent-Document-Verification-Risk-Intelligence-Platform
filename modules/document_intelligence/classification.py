"""Lightweight document-type classification using transparent keyword signals."""

import re
from schemas.common import DocumentType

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


def classify_document(text: str) -> tuple[DocumentType, float, list[str]]:
    """Return (type, heuristic signal strength, warnings). The strength is not a probability."""
    normalized = re.sub(r"\s+", " ", (text or "").lower())
    scores = {kind: sum(1 for p in patterns if p.search(normalized)) for kind, patterns in _PATTERNS.items()}
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return DocumentType.GENERAL, 0.35, ["No strong document-type keyword pattern was found."]
    total = sum(scores.values())
    confidence = min(0.90, 0.50 + 0.10 * scores[best] + 0.05 * (scores[best] / max(total, 1)))
    warnings = []
    if list(scores.values()).count(scores[best]) > 1:
        warnings.append("Document type is ambiguous; review the classification.")
        confidence = min(confidence, 0.55)
    return best, round(confidence, 3), warnings
