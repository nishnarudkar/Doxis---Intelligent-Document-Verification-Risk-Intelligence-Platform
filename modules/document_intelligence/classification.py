"""Lightweight document-type classification using transparent keyword signals."""

import re
from schemas.common import DocumentType

_KEYWORDS = {
    DocumentType.INVOICE: ("invoice", "bill to", "subtotal", "tax", "amount due", "invoice no"),
    DocumentType.RENTAL_AGREEMENT: ("rental agreement", "lease agreement", "monthly rent", "tenant", "landlord", "security deposit"),
    DocumentType.CERTIFICATE: ("certificate", "certify that", "awarded to", "hereby certifies"),
    DocumentType.APPLICATION: ("application form", "applicant", "date of birth", "application number"),
}


def classify_document(text: str) -> tuple[DocumentType, float, list[str]]:
    normalized = re.sub(r"\\s+", " ", (text or "").lower())
    scores = {kind: sum(1 for keyword in keywords if keyword in normalized) for kind, keywords in _KEYWORDS.items()}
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
