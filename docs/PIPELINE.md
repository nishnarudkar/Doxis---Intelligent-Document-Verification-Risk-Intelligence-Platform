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

## OCR reading order

PaddleOCR first reads a page without its 180-degree angle classifier, because the classifier turns short crops upside
down and reads a lone "9" as "6" with high confidence. If the mean confidence is below 0.85 (upside-down pages read at
about 0.7, upright ones at about 0.99) the page is read again with the classifier, and the more confident reading is kept.
If the classifier reading wins, the page is read once more turned by 180 degrees. When that reading is confident too, the
page image itself is turned (`preprocessing_applied: ["rotated_180"]`, plus a processing message), so that labels and
values line up and the preview, visual checks and evidence boxes match the text.

PaddlePaddle's CPU kernels fail ("could not execute a primitive") when a model created on one thread is used from
another, as happens on every Streamlit rerun. `DocumentOCR` therefore runs all Paddle work on one dedicated thread.

Tilted pages are straightened. The skew is the median slope of PaddleOCR's text-line outlines (lines of at least 60 px;
only if the middle half of them agree within 2 degrees, so rotated stamps or sideways margin text do not count). Between
1 and 20 degrees the page is turned by that angle and read again; if a tilt of 0.5 degrees or more remains (outlines
understate strong tilts), it is turned once more from the original. The straightened image becomes the page image
(`preprocessing_applied: ["deskewed_+5.0_degrees"]`, plus a processing message), so preview, visual checks and
evidence boxes match the text. A straightened reading that is clearly less confident is not used.

Labels and values count as one row when their boxes overlap vertically by at least 40% of the smaller box, which
absorbs the tilt that remains after straightening.

## Invoice tables

`table_extraction.py` finds the header row and assigns cells to columns by position: description, quantity, unit price,
amount, then subtotal, tax, discount and total below. Values are copied as printed and empty cells stay absent. Explicit
"Label: value" pairs take precedence, and the LLM never replaces table values. Cells that cannot be attributed mark the
table uncertain, which turns an arithmetic mismatch into `needs_review`.

## Receipts

Receipts are treated as invoices. Many have no title, so besides keywords ("cash bill", "official receipt",
"receipt no") a receipt is recognised by its structure: a total followed by a money figure (decimals or grouping, or a
whole number of 3 to 7 digits that is not a year; only money words such as "RM", "sales" or "incl. GST" in between)
plus a till word (cash, change, card, rounding, GST, cashier, ...). "Bill No." and "date of receipt" alone do not
count, because forms and legislation use them too.

Receipts print "TOTAL   91,000" without a colon. A one-word amount label (total, subtotal, tax, discount) is accepted
without a colon only when an amount stands to its right on the same row, and a one-word date label only when a date is
beside or directly below it. Labels are compared without a currency marker ("Total (RM)") and with OCR's 1/l and 0/o
swaps inside words undone ("Tota1"). A stray colon, or for amounts a lone currency code, between label and value is
skipped. The payable total ("Total Sales Inclusive of GST", "Total Amt Payable") is preferred over the bare "Total" that
also heads the GST summary table. Dates followed by a time ("15/01/2019 11:05AM", also with the space lost) are read,
and so is a date glued to its label ("Date29/01/2018").

Receipts usually print the sale date without a label. On an invoice with no labelled date, a line that holds nothing
but a date (and time) is used (`extraction_method: "date_line"`), but only if the pages show exactly one distinct date;
with several there is no telling which one is the invoice date, and the field stays empty.

Measured with real PaddleOCR and label rules only, on 50 SROIE scans and 50 CORD photos (before -> after):
recognised as invoice 54% -> 90% (SROIE) and 30% -> 80% (CORD); total correct 6% -> 50% with 2 wrong
(SROIE) and 9% -> 64% with 2 wrong (CORD); date 2% -> 66% with 1 wrong (SROIE); subtotal 7% -> 63% (CORD). The
invoice benchmark, the 12 benchmark documents and FUNSD are unchanged. Shop names and addresses carry no label and need
the local model. Remaining date misses are mostly OCR damage ("05/01/201744751PM") and receipts not recognised.

The public-dataset evaluator maps OCR boxes from a straightened page back onto the original image
(`unrotate_box`), since annotations refer to the original. On SROIE this raised box F1 from 0.82 to 0.88.

## Supported, generic and unknown documents

`document_scope()` returns `supported` (one of the six types), `generic_form` (at least five short "Label:" entries) or
`unknown`. It is not a document type and the schema is unchanged. A single keyword counts as a type only within the first
200 characters. FUNSD contains general business forms, not Doxis application forms, so it is reported by scope and not
scored against the six types.

## Review actions

Every finding becomes one step in `AnalysisReport.review_actions`, shown in the dashboard under "What to do":
inconsistencies first ("Investigate: ..."), then warnings ("Review: ..."), each with its page and a rule-specific next
step (`_RULE_ACTIONS` in `modules/integration/analysis.py`; unknown rules fall back to the check's description).
Repeated findings give one step, and checks that could not run add a step pointing to the processing messages. A
document without findings has no actions. The wording follows the verification team's `calculate_risk()`
recommendations; the steps never call a document genuine or fraudulent.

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

Weights: `config/risk_rules.py`. Each rule contributes once. Every inconsistency rule is worth at least 25
points, the start of "moderate", so a single inconsistency never shows a "low" band while the report recommends review
(enforced by tests). The score ranks documents for review; it is not a fraud
probability and 0 does not mean authentic.

## Visual detection (`modules/visual_detection.py`)

Presence heuristics only: none of them establishes authenticity, issuer or signer identity.

- **QR and barcodes:** `zxing-cpp`, reading the page as rendered and then with light Gaussian smoothing (0.8, 1.1). At 220
  dpi barcode bars are 2-3 px wide and their anti-aliased edges defeat a single pass. Formats with a checksum plus Code 39;
  ITF is excluded because it produced wrong payloads. Without `zxing-cpp` the earlier OpenCV path is used.
- **Stamp:** a coloured outline (ring or box) that encloses other coloured marks. Printed coloured text, rules, bars and
  logos are not stamps. The outline is searched twice: in the coloured ink alone, and with dark ink that touches
  coloured ink counted as part of it. Where a black signature crosses a stamp, the overlap is very dark but still
  saturated, and it would otherwise cut the ring open. A stamp found by both searches is reported once.
- **Signature:** one connected, irregular, sparse stroke group larger than the page's text, after removing ruled lines
  and, inside each stamp, only ink of that stamp's own colour. Strokes cut by removed rules or removed stamp ink are
  rejoined at those places only, so a signature across a stamp stays one stroke.

Open items for the module owner:

1. The OpenCV fallback unpacks `detectAndDecode`'s `(text, points, straight)` result as `(success, text, points)`.
2. Errors in the multi-QR OpenCV path are swallowed (`except (cv2.error, AttributeError): pass`).

## Known limitations

- Tilted photos are straightened between 1 and 20 degrees. On the 12 benchmark documents photographed at 0, +-2 to 3,
  +-5, -8, +10 and -12 degrees, 59 to 61 of 71 fields were read at every tilt with no false "missing" warnings (before:
  1 to 16 fields beyond 3 degrees). A tilted page costs two or three OCR passes. Perspective distortion (a page photographed
  at an angle, not just rotated) is not corrected.
- PaddleOCR can miss an isolated single character, such as a lone quantity "1"; the cell is then left empty.
- Tables: one item table with a header row naming description and amount. Several tables, header-less tables and tables
  spanning pages are not extracted. With several tax lines or extra charges the total is flagged, not verified.
- Signatures drawn across stamps, on generated pages with blended inks: on the development set, stamps were found in 0.93
  of crossing cases (before: 0.05) and signatures in 0.86 (before: 0.44). On a held-out set with other stamp shapes,
  colours, signature styles and JPEG scans, the figures were 0.80 (before: 0.65) and 0.52 (before: 0.13). No new false
  detections were found on any set, including the 300 invoices, the 12 benchmark documents and the FUNSD pages. A
  signature in the stamp's own ink colour still hides the stamp, and coloured (not black) signatures across a stamp
  are less reliable.
- Stamps: broken rings, thin outlines and unframed text stamps are missed (held-out recall 0.44); black stamps are never
  found. Signatures on real scans: held-out false-positive rate 0.44 on a small hand-labelled sample.
- Quantity x unit price differences are reported as processing messages. They do not yet contribute to the review
  priority, which would need a check in `modules/verification`.
- The generic-form signal was set on FUNSD training pages only. There is no labelled non-form data, so its false-positive
  rate is unknown.
- Numeric dates are read day first. Text dates need English month names.
- Labels are English and come from a fixed list; other wording needs the LLM or a new entry in the list.
- PaddleOCR 2.x only. PaddleOCR and the 7B model together need roughly 8 GB of free memory.
- Image files carry no analysed metadata; scanned-page tampering is out of scope.
- `modules/ocr_engine.py`, `validation_engine.py`, `risk_assessment.py` and `image_preprocessing.py` belong to the first
  prototype and are no longer used by `app.py`. They are kept until the team agrees to remove them.
- Human review marks are stored locally in `reports/reviews/` without user accounts.
