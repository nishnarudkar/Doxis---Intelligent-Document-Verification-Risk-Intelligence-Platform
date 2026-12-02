"""Initial, configurable review-priority rules. Tune per document type and test data."""

RISK_THRESHOLDS = {
    "low": (0, 24),
    "moderate": (25, 49),
    "high": (50, 74),
    "critical": (75, 100),
}

# Illustrative weights only. A missing element should contribute only when
# that element is required for the selected document type.
# Every rule that reports an inconsistency (severity "high") is worth at least the lower
# bound of "moderate", so that one inconsistency never shows a "low" band while the report
# recommends review. tests/test_verification.py enforces this.
RISK_RULES = {
    "required_field_missing": {"points": 10, "severity": "medium"},
    "critical_field_low_confidence": {"points": 10, "severity": "medium"},  # reserved; see field_needs_review
    "qr_data_mismatch": {"points": 25, "severity": "high"},
    "required_qr_unreadable": {"points": 10, "severity": "medium"},
    "cross_field_date_mismatch": {"points": 25, "severity": "high"},
    "metadata_review_indicator": {"points": 5, "severity": "low"},
    "required_stamp_not_detected": {"points": 10, "severity": "medium"},
    "required_signature_not_detected": {"points": 10, "severity": "medium"},
    "arithmetic_mismatch": {"points": 25, "severity": "high"},
    "invalid_date": {"points": 25, "severity": "high"},
    "document_expired": {"points": 25, "severity": "high"},
    "document_text_unreadable": {"points": 25, "severity": "medium"},
    "required_qr_not_detected": {"points": 10, "severity": "medium"},
    "required_barcode_not_detected": {"points": 10, "severity": "medium"},
    "required_stamp_unreadable": {"points": 10, "severity": "medium"},
    "required_signature_unreadable": {"points": 10, "severity": "medium"},
    "required_barcode_unreadable": {"points": 10, "severity": "medium"},
    "qr_unreadable": {"points": 5, "severity": "low"},
    "barcode_differs": {"points": 5, "severity": "low"},
    "required_field_not_located": {"points": 5, "severity": "low"},
    "field_needs_review": {"points": 5, "severity": "low"},
    "ocr_confidence_low": {"points": 5, "severity": "low"},
    "document_type_unknown": {"points": 5, "severity": "low"},
}
