# Doxis pipeline: how a document becomes an AnalysisReport

```
bytes ── ingestion ── page images ─┬─ OCR (PaddleOCR → Tesseract → PDF text layer*)
         (file checks, SHA-256)    │      └─ classification ─ label rules ─ local LLM** ─► ExtractionResult
                                   │                                                          │
                                   └─ QR / barcode / stamp / signature ──┐                    │
         original bytes ── PDF metadata ─────────────────────────────────┴─ checks ─ risk ─► VerificationResult
                                                                                              │
                         modules/integration/analysis.py ──────────────────────────► AnalysisReport ─► app.py
```

\* only if no OCR engine works, and always labelled. \** optional.

```python
from modules.integration.analysis import analyze_document
report = analyze_document(content, "file.pdf", use_llm=False).report   # schemas.report.AnalysisReport
```

No shared Pydantic schema was changed. A `DocumentError` (a `ValueError`) with a readable message is raised for files that
cannot be processed; every other failure is reported inside the result and does not stop the rest.

## Extraction rules

- Label rules always run. The LLM adds fields; where both find a field and differ, the printed pair wins and is flagged.
- A model value that is not printed on the document is discarded, and so is an amount or date that is already printed
  under a different label, or a value for a field whose label is visibly blank.
- `ExtractedField.confidence` is the model's own estimate and is `None` for rules. OCR confidence stays on the text blocks.
- Fields, labels and "required" flags per document type: `config/document_fields.py`.

## Verification statuses

| Status | Meaning | Shown as |
|---|---|---|
| `mismatch` | Two pieces of information contradict each other | Inconsistency |
| `missing` | A label without a value, or a declared element that is absent | Warning |
| `unreadable` | Could not be read or checked; nothing is concluded | Warning |
| `needs_review` | Weak indicator, or a mismatch built on uncertain values | Warning |
| `pass` / `not_applicable` | Nothing to report | Other checks |

Nothing is expected by default, so a missing QR code, stamp or signature is a finding only if the user declared it.
A detector that crashed yields `unreadable`, never `missing`.

| Check | Rule ids |
|---|---|
| Text and OCR quality, document type | `document_text_unreadable`, `ocr_confidence_low`, `document_type_unknown` |
| Fields | `required_field_missing` (blank), `required_field_not_located`, `field_needs_review` |
| Dates | `invalid_date`, `cross_field_date_mismatch` |
| Arithmetic | `arithmetic_mismatch` (invoice totals, marks) |
| Expiry | `document_expired` |
| Codes | `qr_data_mismatch`, `qr_unreadable`, `barcode_differs` |
| Declared elements | `required_<element>_not_detected`, `required_<element>_unreadable` |
| Metadata | `metadata_review_indicator` |

Weights: `config/risk_rules.py`. Each rule contributes once. The score ranks documents for review; it is not a fraud
probability and 0 does not mean authentic.

## Proposals for `modules/visual_detection.py` (not applied; owner's decision)

1. **Barcodes never decode.** `scripts/generate_dataset.py` prints Code128, but OpenCV's `BarcodeDetector` reads only
   EAN/UPC: 0 of 275 readable barcodes were found. Use `zxing-cpp` or `pyzbar`, or print EAN-13.
2. **Stamp detection is colour only.** It fires on red header text and on every page of the 12-document benchmark
   (8 false positives). Suggestion: require a compact region of minimum size and reject text-shaped components.
3. **Signature detection** counts printed underlines and wide words in the lower half (1 false positive).
4. **Detector errors** in the multi-QR path are swallowed (`except (cv2.error, AttributeError): pass`); record them.
5. `scripts/generate_dataset.py` imports `barcode` (package `python-barcode`), which `requirements.txt` does not list.

## Known limitations

- Line items are read from "Label: amount" pairs. Table layouts are not parsed, so their arithmetic is not checked.
- Numeric dates are read day first. Text dates need English month names.
- Labels are English and come from a fixed list; other wording needs the LLM or a new entry in the list.
- PaddleOCR 2.x only. PaddleOCR and the 7B model together need roughly 8 GB of free memory.
- Image files carry no analysed metadata; scanned-page tampering is out of scope.
- `modules/ocr_engine.py`, `validation_engine.py`, `risk_assessment.py` and `image_preprocessing.py` belong to the first
  prototype and are no longer used by `app.py`. They are kept until the team agrees to remove them.
- Human review marks are stored locally in `reports/reviews/` without user accounts.
