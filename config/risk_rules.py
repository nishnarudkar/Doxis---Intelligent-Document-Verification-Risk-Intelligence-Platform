
"""Configurable rules for document review-priority scoring.

Weights are illustrative review-priority points, not fraud probabilities.
A missing visual element contributes only when required by the document type.
"""

RISK_THRESHOLDS = {
    "low": (0, 24),
    "moderate": (25, 49),
    "high": (50, 74),
    "critical": (75, 100),
}

RISK_RULES = {
    # Required document fields
    "required_field_missing": {
        "points": 10,
        "severity": "medium",
    },
    "required_field_not_located": {
        "points": 5,
        "severity": "low",
    },

    # OCR and extraction quality
    "critical_field_low_confidence": {
        "points": 10,
        "severity": "medium",
    },
    "field_needs_review": {
        "points": 5,
        "severity": "low",
    },
    "ocr_confidence_low": {
        "points": 5,
        "severity": "low",
    },
    "document_text_unreadable": {
        "points": 25,
        "severity": "medium",
    },
    "document_type_unknown": {
        "points": 5,
        "severity": "low",
    },

    # QR verification
    "qr_data_mismatch": {
        "points": 25,
        "severity": "high",
    },
    "qr_unreadable": {
        "points": 5,
        "severity": "low",
    },
    "required_qr_unreadable": {
        "points": 10,
        "severity": "medium",
    },
    "required_qr_not_detected": {
        "points": 10,
        "severity": "medium",
    },

    # Barcode verification
    "barcode_differs": {
        "points": 5,
        "severity": "low",
    },
    "barcode_unreadable": {
        "points": 5,
        "severity": "low",
    },
    "required_barcode_unreadable": {
        "points": 10,
        "severity": "medium",
    },
    "required_barcode_not_detected": {
        "points": 10,
        "severity": "medium",
    },

    # Visual verification
    "required_stamp_not_detected": {
        "points": 10,
        "severity": "medium",
    },
    "required_signature_not_detected": {
        "points": 10,
        "severity": "medium",
    },
    "required_stamp_unreadable": {
        "points": 10,
        "severity": "medium",
    },
    "required_signature_unreadable": {
        "points": 10,
        "severity": "medium",
    },

    # Cross-field and arithmetic verification
    "cross_field_date_mismatch": {
        "points": 20,
        "severity": "high",
    },
    "invalid_date": {
        "points": 20,
        "severity": "high",
    },
    "arithmetic_mismatch": {
        "points": 25,
        "severity": "high",
    },

    # Document expiry and forensic indicators
    "document_expired": {
        "points": 20,
        "severity": "high",
    },
    "metadata_review_indicator": {
        "points": 5,
        "severity": "low",
    },
}
