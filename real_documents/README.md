# Real documents

Put your own scanned or photographed documents here (PDF, PNG, JPG or TIFF; subfolders are fine).
Everything in this folder except this file is ignored by git, so documents and labels are never committed.

Use documents you are allowed to use, and remove or black out what you do not need, such as ID numbers,
addresses or signatures of people who have not agreed. Rename files to neutral names (`invoice_01.jpg`).
Doxis runs locally; with `--use-llm` the text goes to your local Ollama only.

## Steps

1. Copy the documents here.
2. Pre-fill labels with Doxis's own reading:

   ```
   python scripts/evaluate_real_documents.py --draft
   ```

3. Open `labels.json` and, for each document, check every value **against the paper document, not against the
   pre-filled text** (a pre-filled value is only a starting point and is often wrong). Then set `"reviewed": true`.
4. Score:

   ```
   python scripts/evaluate_real_documents.py
   ```

   The report is in `reports/real/`. The `.md` summary shows no document values and can be shared; the `.json`
   details contain values and should stay local.

Running `--draft` again only adds entries for new files; it never changes entries you have edited.

## One entry

```json
{
  "file": "invoice_01.jpg",
  "reviewed": true,
  "document_type": "invoice",
  "fields": {"invoice_number": "INV-2041", "invoice_date": "03/11/2026", "total_amount": "1,180.00"},
  "absent_fields": ["discount_amount"],
  "elements": {"qr": false, "barcode": false, "stamp": true, "signature": true},
  "has_problem": false,
  "notes": "phone photo, slight tilt"
}
```

- `document_type`: `invoice`, `certificate`, `rental_agreement`, `application`, `academic_marksheet`,
  `identity_document`, `general` or `other`.
- `fields`: the value **as printed** on the document. Dates and amounts may be written in any common form; they are
  compared as dates and amounts. Every field in a reviewed entry needs a value: fill in the ones Doxis left `null`,
  or move them to `absent_fields`.
- `absent_fields`: fields that are not on the document or are left blank. If Doxis fills one of them anyway, it
  counts as spurious.
- Fields Doxis found that are neither in `fields` nor in `absent_fields` are listed as unlabelled, not scored. Field
  names are those of `config/document_fields.py`. Tables and lists (line items, subject marks) are not scored.
- `elements`: whether the document carries a QR code, barcode, stamp or signature. Use `null` when unsure.
- `has_problem`: `true` only if the document really contains an inconsistency Doxis is meant to catch: dates that
  contradict each other or are impossible, totals that do not add up, an expired document, a QR code or barcode that
  disagrees with the printed text. A clean document is `false`; `null` leaves it out of that measure.
- `reference_date` at the top of the file is "today" for expiry checks, so results do not change from day to day.

## What the report measures

Document type accuracy; fields correct, wrong, missed and spurious (overall and per field); presence of QR codes,
barcodes, stamps and signatures (found when present, found when absent); whether documents with a real problem are
flagged as inconsistent; how many warnings documents without a problem get; OCR confidence; straightened pages; time.

With fewer than about 30 documents treat every rate as a rough indication: one document more or less moves it a lot.
