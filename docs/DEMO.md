# Doxis live demo (about 10 minutes)

Every result below was checked on 2 December 2026 with PaddleOCR and label rules only (local model off). The documents
are in `sample_documents/demo/` and are fictional.

## Before the demo

1. Close programs you do not need. PaddleOCR needs about 2 GB of free memory; with the local model about 8 GB.
2. Start the app from the project folder:

   ```powershell
   venv\Scripts\activate
   streamlit run app.py
   ```

   The browser opens at http://localhost:8501.
3. Upload `1_clean_invoice.pdf` once before the audience arrives. The first analysis loads the OCR models (about 20
   seconds); later documents take a few seconds.
4. In the sidebar, set **Reference date** to **2 December 2026**, so the expiry result matches this script on any day.
5. Leave **Use the local model** off unless Ollama is running and enough memory is free (see the end).

Opening line: *"Doxis reads a document, checks it for contradictions and tells a reviewer what to look at. It runs
entirely on this laptop. It never says a document is genuine or fake. It ranks documents for a human to review."*

## Scene 1: a clean invoice (1 minute)

Upload `1_clean_invoice.pdf`.

- **Document type** Invoice, **Review priority** 0/100, band low.
- **What to do**: "No additional action indicated by the configured checks."
- **Fields** tab: invoice number, date and amounts, each with the page evidence it was read from.
- **Findings** tab, Visual elements: QR code, barcode, stamp and signature found; the QR and barcode are decoded.

Say: *"Zero does not mean authentic. It means none of the checks found a contradiction."* (The caption under the
summary says the same.)

## Scene 2: an expired identity document (1 minute)

Upload `2_expired_id.pdf`.

- **Document type** Identity document, **Review priority** 25/100, band moderate.
- **What to do**: "Investigate: Expiry date (page 1) - confirm whether an expired document is acceptable here".
- **Review priority** tab: one contribution, "Document expired", 25 points, with its reason.

Say: *"Every point in the score has a rule and a reason. Nothing is a black box."*

## Scene 3: marks that do not add up (1 minute)

Upload `3_marks_total_wrong.pdf`.

- **Document type** Academic marksheet, **Review priority** 25/100, band moderate.
- **What to do**: "Investigate: Marks total (page 1) - recalculate the totals from the printed components".
- **Fields** tab: the subject marks (Mathematics 78, Programming 82, ...) and the printed total, 390, which their sum
  does not match.

## Scene 4: QR code disagrees, and a declared stamp is missing (2 minutes)

In the sidebar, select **QR code**, **Stamp** and **Signature** under *Elements this document should carry*. Upload
`4_certificate_qr_mismatch.pdf`.

- **Review priority** 35/100, band moderate: QR content 25 points, expected stamp 10 points.
- **What to do**:
  1. "Investigate: QR content (page 1) - compare the decoded QR data with the printed values and confirm with the issuer"
  2. "Review: Expected stamp - check the page image for the expected element"
- **Findings** tab: the decoded QR text next to the printed values.

Say: *"Nothing is expected by default. A missing stamp is a finding only because I declared that this certificate
should carry one."* Clear the selection afterwards.

## Scene 5: contradicting dates in a rental agreement (1 minute)

Upload `5_rental_dates_conflict.pdf`.

- **Review priority** 25/100, band moderate.
- **What to do**: "Investigate: Repeated date: start_date (page 1) - check which of the printed dates is correct".

## Scene 6: a tilted phone photo (1 minute)

Upload `6_tilted_photo_marksheet.jpg` (a mark sheet photographed 7 degrees off).

- **Processing messages**: "The page was tilted by 7.4 degrees and has been straightened before reading."
- **Preview** tab: the straightened page. **Fields** tab: mark sheet number, student, exam date, subject marks and the
  total 400 are read (only the programme name loses its spaces). QR code, stamp and signature are found.
- **Review priority** 0/100.

Say: *"Photos are rarely straight. Doxis measures the tilt from the text lines and straightens the page first."*

## Scene 7: human review and the report (1 minute)

On any document, open **Human review**, choose a status, type a note and save. Then **Download report (JSON)**: the
full result, bound to the file by its SHA-256 hash.

## Questions you may get

- **"Is it detecting fraud?"** No. It finds contradictions and missing elements and ranks documents for review. The
  score is a review priority, not a probability of fraud.
- **"How accurate is it?"** See the report, chapter 6. In short: 300 synthetic invoices fully correct; on 50 real
  receipt scans (SROIE) it now recognises 90% as invoices and reads the total in 50% and the date in 66% without a model.
  Real documents of the other five types have not been tested yet.
- **"Does it send data anywhere?"** No. OCR and the optional model run on this computer.
- **"What about a stamp or signature check?"** It detects their presence only. It cannot tell who signed or whether a
  stamp is genuine. On real scans the signature detector still flags some pages without a signature.

## Optional: the local model

Only with about 8 GB of free memory. Start Ollama, tick **Use the local model (qwen2.5:7b)**, and upload a document
again. The model adds fields that have no printed label; where it disagrees with a printed label, the label wins and
the field is flagged. If Ollama is not running, a warning says so and the labels-only result is shown.

## If something goes wrong

- *Analysis takes long or fails*: memory is short. Close programs and upload again.
- *"This document could not be processed."*: the file is damaged, too large (over 20 MB) or has more than 30 pages.
- *Different OCR confidence or slightly different numbers*: OCR varies a little between machines. The findings above
  should not change.
