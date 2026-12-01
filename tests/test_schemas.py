from schemas.common import BoundingBox, CheckStatus, DocumentType
from schemas.extraction import ExtractedField, ExtractionResult
from schemas.verification import RiskAssessment, VerificationResult


def test_bounding_box_rejects_inverted_coordinates():
    try:
        BoundingBox(x1=10, y1=10, x2=5, y2=20)
    except ValueError:
        return
    raise AssertionError("Expected invalid bounding box to fail validation")


def test_extraction_result_contract():
    result = ExtractionResult(
        filename="sample.pdf",
        source_file_hash="a" * 64,
        document_type=DocumentType.INVOICE,
        page_count=1,
        extracted_fields={
            "invoice_number": ExtractedField(
                value="INV-001", confidence=0.91, page_number=1,
                evidence=[{"page_number": 1, "text": "Invoice No: INV-001"}],
            )
        },
    )
    assert result.extracted_fields["invoice_number"].value == "INV-001"
    assert result.model_dump(mode="json")["schema_version"] == "1.0"


def test_verification_result_contract():
    result = VerificationResult(
        source_file_hash="b" * 64,
        checks=[{
            "check_name": "qr_id_match",
            "status": CheckStatus.PASS,
            "description": "Printed and decoded IDs match.",
        }],
        risk_assessment=RiskAssessment(
            score=5, category="low", explanation="Few review indicators."
        ),
    )
    assert result.checks[0].status == CheckStatus.PASS
    assert result.risk_assessment.is_fraud_probability is False
