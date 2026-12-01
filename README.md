# Intelligent Document Verification & Risk Assessment — 48-hour MVP

A local Streamlit application for general-purpose PDF and image document analysis.

## MVP features
- PDF rendering and image ingestion
- Conservative OCR preprocessing
- OCR through Tesseract (optional system dependency)
- QR detection and decoding
- Heuristic coloured stamp-like mark detection
- Heuristic lower-page signature-like mark detection
- Configurable presence checks
- Explainable rule-based review-priority score
- JSON report download

## Important limitations
- The risk score is not a probability of fraud.
- QR decoding does not validate the destination, issuer or cryptographic authenticity.
- Stamp/signature checks detect visual patterns only; they do not establish genuineness or signer identity.
- "Any document type" means generic intake and analysis, not guaranteed field extraction for every document type.
- Heuristic visual checks can produce false positives and false negatives.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Tesseract OCR installation
The Python package `pytesseract` is only a wrapper. Install the Tesseract OCR executable separately and ensure it is available on PATH.
If Tesseract is unavailable, the app will still run, but OCR may return an unavailable status.

## Run
```bash
streamlit run app.py
```

## Suggested team ownership
- Person 1: document_processor.py, image_preprocessing.py, ocr_engine.py
- Person 2: visual_detection.py, validation_engine.py, risk_assessment.py
- Both: app.py integration, tests, README and demo

## Demo test cases
1. Digitally generated PDF with selectable text.
2. Scanned PDF or image containing printed text.
3. Document containing a QR code.
4. Document with a coloured stamp-like mark.
5. Document with a handwritten mark near the lower half.
6. A blank or low-quality page.

## Risk scoring interpretation
The score is a rule-based review-priority indicator for this MVP. Configure required checks for the document being reviewed. Do not describe it as an automated fraud verdict.


## Project architecture (foundation)

The repository is being organised into three areas:

- `modules/document_intelligence/`: ingestion, preprocessing, OCR, classification and local-LLM extraction (Developer A).
- `modules/verification/`: QR/barcode, stamp/signature presence checks, metadata, consistency and risk rules (Developer B).
- `modules/integration/`: orchestration and report aggregation.

Shared Pydantic v2 contracts live in `schemas/`. See [docs/INTEGRATION_CONTRACT.md](docs/INTEGRATION_CONTRACT.md) before implementing module interfaces.

The existing root-level MVP modules and `app.py` are retained during this transition. New work should go into the package directories; do not move or delete the existing files until the replacement pipeline is integrated and tested.

## Development setup

Install Python dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Pydantic v2 is used for shared schemas. Run tests with `pytest`.
