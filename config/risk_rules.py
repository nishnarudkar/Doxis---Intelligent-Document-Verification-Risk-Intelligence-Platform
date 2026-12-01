"""Initial, configurable review-priority rules. Tune per document type and test data."""

RISK_THRESHOLDS = {
    "low": (0, 24),
    "moderate": (25, 49),
    "high": (50, 74),
    "critical": (75, 100),
}

# Illustrative weights only. A missing element should contribute only when
# that element is required for the selected document type.
RISK_RULES = {
    "required_field_missing": {"points": 10, "severity": "medium"},
    "critical_field_low_confidence": {"points": 10, "severity": "medium"},
    "qr_data_mismatch": {"points": 25, "severity": "high"},
    "required_qr_unreadable": {"points": 10, "severity": "medium"},
    "cross_field_date_mismatch": {"points": 20, "severity": "high"},
    "metadata_review_indicator": {"points": 5, "severity": "low"},
    "required_stamp_not_detected": {"points": 10, "severity": "medium"},
    "required_signature_not_detected": {"points": 10, "severity": "medium"},
}
