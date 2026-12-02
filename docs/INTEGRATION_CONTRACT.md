# Doxis shared integration contract (v1.1)

This contract is the boundary between Developer A (document intelligence) and Developer B (verification intelligence).

## Developer A: ExtractionResult

Return a validated `schemas.extraction.ExtractionResult` containing:
- original filename and SHA-256 hash;
- document type and page count;
- extracted fields with values, confidence estimates, page references and evidence spans;
- page-level OCR text and optional text blocks/bounding boxes;
- model name and warnings.

## Developer B: VerificationResult

Consume original page images plus the ExtractionResult (or its JSON representation), then return a validated `schemas.verification.VerificationResult` containing:
- QR/barcode/stamp/signature presence observations;
- decoded QR data where available;
- PDF metadata and file hash;
- explicit verification checks with status, severity and evidence;
- optional explainable risk assessment.

## Integration layer: AnalysisReport

`modules/integration/analysis.py` combines both results into `schemas.report.AnalysisReport` with:
- `review_recommendation`: one overall sentence;
- `review_actions` (added in schema version 1.1): one concrete step per finding, inconsistencies first, such as
  "Investigate: QR content (page 1) - compare the decoded QR data with the printed values ...". The "Investigate" /
  "Review" wording follows the verification team's `calculate_risk()` recommendations.

Version 1.1 only adds `review_actions`, which defaults to an empty list, so reports saved as 1.0 still load. Because
all schemas forbid unknown fields, a copy of the 1.0 schema would reject a 1.1 report: update both sides together.

## Non-negotiable rules

1. Both results must carry the SHA-256 hash of the same original uploaded file.
2. Page numbers are 1-based. Bounding boxes use original-page pixel coordinates in x1, y1, x2, y2 order.
3. Confidence values are estimates in the range 0.0–1.0; do not interpret them as authenticity probabilities.
4. Missing or unreadable data must be represented explicitly; never fabricate extracted values.
5. Stamp/signature detection means visual presence only, not genuineness or signer identity.
6. QR decoding does not establish issuer trust or authenticity.
7. Risk score is a review-priority heuristic, not a probability of fraud or an automated authenticity verdict.
8. Use `model_dump(mode="json")` to serialise Pydantic v2 models between modules.

## Example integration sequence

```python
extraction = run_document_intelligence(uploaded_file)
verification = run_verification(
    original_pages=pages,
    extraction=extraction,
    source_file_hash=extraction.source_file_hash,
)
report = AnalysisReport(
    filename=extraction.filename,
    source_file_hash=extraction.source_file_hash,
    extraction=extraction,
    verification=verification,
)
```

The function names above describe the intended interface; implement them in the integration layer.
