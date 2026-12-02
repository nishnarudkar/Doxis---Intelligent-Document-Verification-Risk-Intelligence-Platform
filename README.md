# Doxis — Intelligent Document Verification & Risk Intelligence Platform

Doxis is a local-first document analysis platform built for structured extraction, visual verification, and explainable risk assessment across six document categories. It runs entirely on-premises: no cloud APIs, no external data transmission, no mandatory paid services.

---

## Table of Contents

1. [What Doxis Does](#what-doxis-does)
2. [Supported Document Types](#supported-document-types)
3. [Architecture Overview](#architecture-overview)
4. [Repository Structure](#repository-structure)
5. [Quick Start](#quick-start)
6. [Installation](#installation)
7. [Running the Application](#running-the-application)
8. [Module Reference](#module-reference)
9. [Schemas and Contracts](#schemas-and-contracts)
10. [Risk Scoring](#risk-scoring)
11. [Public Dataset Evaluation](#public-dataset-evaluation)
12. [Running Tests](#running-tests)
13. [Configuration](#configuration)
14. [Important Limitations](#important-limitations)
15. [Licence and Ethics Notice](#licence-and-ethics-notice)

---

## What Doxis Does

Doxis accepts a PDF or image file and runs it through a multi-stage pipeline:

1. **Ingestion** — renders PDF pages to images or loads image files directly; computes a SHA-256 file hash for chain-of-custody tracking.
2. **Preprocessing** — applies conservative denoising and grayscale conversion to improve OCR reliability without destroying evidence.
3. **OCR** — extracts text using PaddleOCR 2.x with automatic fallback to Tesseract when PaddleOCR is unavailable.
4. **Classification** — identifies document type (invoice, certificate, rental agreement, etc.) using transparent keyword signals.
5. **Structured Extraction** — optionally calls a local Ollama LLM to extract named fields with supporting evidence quotes. Evidence is verified against OCR output before acceptance.
6. **Visual Detection** — detects QR codes, barcodes, coloured stamp-like marks, and handwritten signature-like marks in page images.
7. **Forensic Analysis** — reads PDF metadata (creation date, producer, encryption status) for review indicators.
8. **Consistency Checks** — applies configurable rule-based checks for required fields, date logic, and QR payload matching.
9. **Risk Assessment** — aggregates check results into an explainable, point-based review-priority score with per-rule attribution.
10. **Reporting** — produces a downloadable JSON report and a Streamlit dashboard view.

Additionally, an optional public-dataset evaluation pipeline benchmarks the OCR, extraction, and classification components against six published research datasets.

---

## Supported Document Types

| Type | Example keyword signals |
|------|-------------------------|
| Invoice | invoice, bill to, subtotal, amount due, grand total |
| Rental Agreement | rental agreement, lease agreement, monthly rent, tenant, landlord |
| Certificate | certificate, certify that, awarded to |
| Application Form | application form, applicant, application number, requested service |
| Academic Marksheet | marksheet, statement of marks, marks obtained, semester, roll number |
| Identity Document | identity card, passport, driving licence, date of expiry |

The classifier returns a confidence estimate and flags ambiguous cases for review. Classification confidence is a signal, not a certainty.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Streamlit Dashboard (app.py)                  │
└────────────────────────────┬────────────────────────────────────────┘
                             │
          ┌──────────────────▼──────────────────┐
          │   modules/document_intelligence/     │  Developer A
          │                                      │
          │  ingestion → preprocessing → OCR     │
          │       → classification → extraction  │
          └──────────────────┬──────────────────┘
                             │  ExtractionResult (Pydantic)
          ┌──────────────────▼──────────────────┐
          │   modules/verification/              │  Developer B
          │                                      │
          │  QR/barcode detection                │
          │  stamp/signature detection           │
          │  PDF forensic metadata               │
          │  cross-field consistency checks      │
          │  risk assessment                     │
          └──────────────────┬──────────────────┘
                             │  VerificationResult (Pydantic)
          ┌──────────────────▼──────────────────┐
          │   schemas/report.py                  │
          │   AnalysisReport (combined output)   │
          └──────────────────────────────────────┘
```

The integration contract between modules is defined in [`docs/INTEGRATION_CONTRACT.md`](docs/INTEGRATION_CONTRACT.md). Both modules exchange validated Pydantic v2 models. The shared SHA-256 hash binds every result to the original file.

---

## Repository Structure

```
Doxis/
│
├── app.py                              # Streamlit entry point
├── requirements.txt                    # Core dependencies
├── requirements-ocr.txt                # Optional PaddleOCR dependency
│
├── config/
│   ├── settings.py                     # Paths, limits, model names
│   └── risk_rules.py                   # Risk rule weights and thresholds
│
├── schemas/
│   ├── common.py                       # Shared types: DocumentType, BoundingBox, etc.
│   ├── extraction.py                   # ExtractionResult contract
│   ├── verification.py                 # VerificationResult contract
│   └── report.py                       # AnalysisReport (combined output)
│
├── modules/
│   ├── document_intelligence/          # Developer A: ingestion → extraction
│   │   ├── ingestion.py
│   │   ├── preprocessing.py
│   │   ├── ocr.py                      # PaddleOCR + Tesseract fallback
│   │   ├── classification.py
│   │   ├── extraction.py               # LLM-backed field extraction
│   │   ├── local_llm.py                # Ollama client (stdlib only)
│   │   └── pipeline.py                 # run_document_intelligence()
│   │
│   ├── verification/                   # Developer B: visual + risk checks
│   └── integration/                    # Orchestration layer
│
├── public_datasets/                    # Optional evaluation pipeline
│   ├── adapters/                       # One adapter per public dataset
│   ├── normalization/                  # Shared schema and annotation normalizers
│   ├── evaluation/                     # Metrics, runner, report generator
│   └── config/datasets.yaml           # Dataset registry with licences
│
├── scripts/
│   ├── download_public_datasets.py
│   ├── prepare_public_datasets.py
│   └── evaluate_public_datasets.py
│
├── datasets/                           # Downloaded dataset data (git-ignored)
├── data/
│   ├── uploads/                        # Runtime upload staging (git-ignored)
│   └── processed/                      # Runtime processing cache (git-ignored)
├── reports/                            # Generated reports (git-ignored)
├── sample_documents/                   # Synthetic benchmark documents
├── tests/                              # pytest test suite
└── docs/
    └── INTEGRATION_CONTRACT.md
```

---

## Quick Start

```powershell
# 1. Clone and enter the project
git clone https://github.com/nishnarudkar/Doxis---Intelligent-Document-Verification-Risk-Intelligence-Platform.git
cd Doxis---Intelligent-Document-Verification-Risk-Intelligence-Platform

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Install core dependencies
pip install -r requirements.txt

# 4. Run the Streamlit dashboard
streamlit run app.py
```

The app opens at `http://localhost:8501`. Upload any supported file (PDF, PNG, JPG, TIFF) to begin.

---

## Installation

### Core dependencies

```powershell
pip install -r requirements.txt
```

| Package | Version | Purpose |
|---------|---------|---------|
| `streamlit` | ≥1.50 | Dashboard UI |
| `pymupdf` | ≥1.24 | PDF rendering |
| `opencv-python-headless` | ≥4.9 | Image processing and visual detection |
| `numpy` | ≥1.26 | Array operations |
| `Pillow` | ≥10.0 | Image loading |
| `pytesseract` | ≥0.3.10 | Tesseract OCR wrapper |
| `pydantic` | ≥2.6, <3.0 | Schema validation |
| `pytest` | ≥8.0 | Test runner |

### Tesseract OCR (required for OCR fallback)

`pytesseract` is a Python wrapper only. The Tesseract executable must be installed separately.

**Windows:** Download the installer from [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and add the installation directory to `PATH`.

**macOS:**
```bash
brew install tesseract
```

**Ubuntu/Debian:**
```bash
sudo apt install tesseract-ocr
```

Verify: `tesseract --version`

### PaddleOCR (optional, recommended for accuracy)

PaddleOCR requires a PaddlePaddle build that matches your Python version, operating system, and CUDA runtime. Install PaddlePaddle first following the [official installation guide](https://www.paddlepaddle.org.cn/en/install/quick), then:

```powershell
pip install -r requirements-ocr.txt
```

> **Note:** Do not install a random CUDA wheel. A mismatched PaddlePaddle/CUDA build fails at import time. Use `use_gpu=False` until you have confirmed the installation. If PaddleOCR is unavailable, the pipeline automatically falls back to Tesseract.

### Ollama (optional, required for structured field extraction)

The LLM extraction step calls a locally running [Ollama](https://ollama.com) server. Install Ollama, pull the model, and start the server:

```bash
ollama pull qwen2.5:7b
ollama serve
```

The model and server URL are configurable in `config/settings.py`. The pipeline runs with `use_llm=False` when Ollama is not available; OCR text and keyword classification remain functional.

### Optional dependencies for public dataset evaluation

```powershell
# HuggingFace dataset downloads (SROIE, CORD, RVL-CDIP)
pip install datasets
```

---

## Running the Application

```powershell
streamlit run app.py
```

The dashboard shows, for one PDF or image (up to 20 MB and 30 pages): findings split into inconsistencies and warnings
with their evidence, the review priority and what contributed to it, extracted fields with evidence, text with OCR
confidence, a page preview, and a form to mark the document for human review. The report can be downloaded as JSON.
It never states that a document is authentic.

### Using the pipeline programmatically

```python
from modules.document_intelligence.pipeline import run_document_intelligence

with open("my_document.pdf", "rb") as fh:
    content = fh.read()

document, extraction = run_document_intelligence(
    content=content,
    filename="my_document.pdf",
    use_paddle=True,
    use_gpu=False,
    use_llm=False,         # Set True if Ollama is running
)

print(extraction.document_type)
print(extraction.extracted_fields)
print(extraction.raw_text[:500])
```

---

## Module Reference

### `modules/document_intelligence/`

| File | Responsibility |
|------|---------------|
| `ingestion.py` | Accepts bytes + filename; delegates to `document_processor.py`; returns `LoadedDocument` with page images and SHA-256 hash |
| `preprocessing.py` | Grayscale conversion, mild NL-means denoising; conservative by design to preserve evidence |
| `ocr.py` | `DocumentOCR` class; PaddleOCR 2.x primary, Tesseract fallback; returns `OCRResult` with text blocks and bounding boxes |
| `classification.py` | Keyword-signal classifier; returns `DocumentType`, confidence, and warnings |
| `extraction.py` | Calls Ollama via `local_llm.py`; validates evidence quotes against OCR text; sets `needs_review=True` on unverifiable evidence |
| `label_extraction.py` | Label/value extraction without a model; copies values and their location from the page |
| `table_extraction.py` | Invoice line items and totals from table layout |
| `local_llm.py` | Minimal Ollama client using `urllib` only; raises `LocalLLMError` on connection failure |
| `pipeline.py` | `run_document_intelligence()` — end-to-end orchestration from bytes to `ExtractionResult` |

### `modules/verification/`

`engine.run_verification()` turns page images and an `ExtractionResult` into a `VerificationResult`: QR/barcode/stamp/
signature presence, PDF metadata indicators, consistency checks and an explainable review priority.

### `modules/integration/`

`analysis.analyze_document()` runs everything and returns the unified `AnalysisReport`; `reviews.py` stores human review
marks. See [docs/PIPELINE.md](docs/PIPELINE.md) for data flow, rules, statuses and known limitations.

### `config/settings.py`

| Setting | Default | Description |
|---------|---------|-------------|
| `MAX_UPLOAD_MB` | 20 | Maximum file upload size |
| `SUPPORTED_EXTENSIONS` | `.pdf .png .jpg .jpeg .tif .tiff` | Accepted file types |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server address |
| `OLLAMA_TEXT_MODEL` | `qwen2.5:7b` | Model used for structured extraction |

---

## Schemas and Contracts

All inter-module data flows through validated Pydantic v2 models. The contract is documented in [`docs/INTEGRATION_CONTRACT.md`](docs/INTEGRATION_CONTRACT.md).

### Key models

**`ExtractionResult`** (`schemas/extraction.py`)
```python
ExtractionResult(
    filename="invoice.pdf",
    source_file_hash="<sha256>",        # Binds result to original file
    document_type=DocumentType.INVOICE,
    page_count=2,
    extracted_fields={
        "invoice_number": ExtractedField(
            value="INV-2024-001",
            confidence=0.87,            # Model confidence, NOT authenticity
            page_number=1,
            evidence=[EvidenceSpan(text="INV-2024-001", page_number=1)],
            needs_review=False,
        )
    },
    raw_text="...",
)
```

**`VerificationResult`** (`schemas/verification.py`)
```python
VerificationResult(
    source_file_hash="<sha256>",
    detections=[
        DetectionResult(element="qr", detected=True, decoded_data="INV-2024-001", ...)
    ],
    checks=[
        VerificationCheck(check_name="qr_id_match", status=CheckStatus.PASS, ...)
    ],
    risk_assessment=RiskAssessment(
        score=12,
        category="low",
        is_fraud_probability=False,     # Always False — this is a heuristic score
        explanation="...",
    ),
)
```

**Non-negotiable rules** (from the integration contract):
- Both results carry the same SHA-256 hash of the original file.
- Page numbers are 1-based. Bounding boxes use original-page pixel coordinates.
- Confidence values are in `[0.0, 1.0]`. They are model estimates, not authenticity scores.
- Missing data is explicit (`None` or `CheckStatus.MISSING`). Values are never fabricated.
- Use `model.model_dump(mode="json")` to serialise between modules.

---

## Risk Scoring

The risk score is a **review-priority heuristic**, not a fraud probability. A score of 80 does not mean the document is fraudulent; it means the document has multiple indicators that warrant human review.

### Score bands

| Band | Range | Interpretation |
|------|-------|---------------|
| Low | 0–24 | Few or no review indicators found |
| Moderate | 25–49 | Some indicators present; review recommended |
| High | 50–74 | Multiple indicators; escalate for review |
| Critical | 75–100 | Many indicators; treat as high-priority review |

### Contributing rules

| Rule | Points | Severity |
|------|--------|---------|
| Required field missing | 10 | Medium |
| Critical field low confidence | 10 | Medium |
| QR data mismatch | 25 | High |
| Required QR unreadable | 10 | Medium |
| Cross-field date mismatch | 20 | High |
| Metadata review indicator | 5 | Low |
| Required stamp not detected | 10 | Medium |
| Required signature not detected | 10 | Medium |

Rules and weights are configurable in `config/risk_rules.py`. Missing visual elements only contribute when that element is required for the selected document type.

---

## Public Dataset Evaluation

An optional evaluation pipeline benchmarks Doxis against six published research datasets. Full documentation is in [`public_datasets/README.md`](public_datasets/README.md).

### Supported datasets

| Dataset | Document type | Ground truth available |
|---------|--------------|----------------------|
| FUNSD | Application form | OCR text, key-value pairs, bounding boxes |
| SROIE | Receipt (invoice-like) | OCR text, 4 structured fields, bounding boxes |
| CORD | Receipt (invoice-like) | OCR text, semantic fields, bounding boxes |
| MIDV-500 | Identity document | Field values (positional names), document corners |
| EPHOIE *(optional)* | Exam paper header | OCR text, header fields |
| RVL-CDIP *(optional)* | Mixed document classification | Classification labels only |

### Metrics implemented

- **OCR:** Character Error Rate (CER), Word Error Rate (WER)
- **Field extraction:** Exact Match, Normalised Exact Match, field-level Precision / Recall / F1, token F1
- **Classification:** Accuracy, macro Precision / Recall / F1, confusion matrix
- **Bounding boxes:** IoU, detection Precision / Recall / F1 at configurable threshold

### Quick evaluation (no dataset download required)

```powershell
# Unit tests cover the pipeline without data; with FUNSD present, self-test it:
python scripts/evaluate_public_datasets.py --datasets funsd --predictor echo

# Synthetic benchmark (separate from public datasets)
python scripts/evaluate_synthetic_benchmark.py --root path/to/doxis_benchmark_v1

# Verification team's 300 synthetic invoices (directory that contains data/ground_truth.json)
python scripts/evaluate_invoice_benchmark.py --root path/to/checkout
```

### Download and evaluate

```powershell
# Install optional dependencies first
pip install "datasets>=2.19"

# Download FUNSD (199 forms; non-commercial research use)
python scripts/download_public_datasets.py --datasets funsd

# Prepare the sample index
python scripts/prepare_public_datasets.py --datasets funsd

# Evaluate against the Doxis OCR pipeline
python scripts/evaluate_public_datasets.py --datasets funsd --predictor doxis --max-samples 20
```

Reports are written to `reports/public_datasets/<dataset>/` in JSON, CSV, and Markdown formats.

---

## Running Tests

```powershell
# Activate venv first
.venv\Scripts\Activate.ps1

# Run the full test suite
python -m pytest tests/ -v
```

Expected output: **512 tests passing** (about 30 seconds; no OCR engine, model or network needed).

| Test file | Coverage |
|-----------|---------|
| `tests/test_schemas.py` | Pydantic schema validation, BoundingBox constraints, contract shapes |
| `tests/test_document_intelligence.py` | Classifier, extraction, ingestion validation |
| `tests/test_dataset_adapters.py` | All six dataset adapters using temporary-directory fixtures |
| `tests/test_normalization.py` | Text, date, amount, label normalisation functions |
| `tests/test_public_dataset_pipeline.py` | Real layouts, downloader, predictors, runner, reports, scripts |
| `tests/test_document_pipeline.py` | Ingestion, classification, OCR fallback, rule and LLM extraction, failures |
| `tests/test_visual_detection.py` | QR, barcode, stamp and signature presence detectors |
| `tests/test_table_extraction.py` | Invoice tables, row arithmetic, document scope |
| `tests/test_verification.py` | Checks, metadata, risk, engine, unified report, review marks |
| `tests/test_dashboard.py` | Streamlit dashboard |
| `tests/test_invoice_benchmark.py` | 300-invoice evaluator |
| `tests/test_synthetic_benchmark.py` | Synthetic benchmark evaluation |
| `tests/test_evaluation.py` | CER/WER, extraction F1, classification metrics, IoU, evaluation runner, report writer |

No test requires a live Ollama server, an internet connection, or a downloaded public dataset.

---

## Configuration

### `config/settings.py`

```python
MAX_UPLOAD_MB = 20
SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_TEXT_MODEL = os.environ.get("DOXIS_OLLAMA_MODEL", "qwen2.5:7b")
```

Change `OLLAMA_TEXT_MODEL` to any model you have pulled locally. Larger models improve extraction quality at the cost of latency.

### `config/risk_rules.py`

Adjust `RISK_RULES` to change how much each finding contributes to the review-priority score. Adjust `RISK_THRESHOLDS` to change how the score maps to Low / Moderate / High / Critical.

### `public_datasets/config/datasets.yaml`

Controls which datasets are available to the downloader, their local storage paths, sample caps, and licence metadata. Each dataset is `enabled: false` by default and must be explicitly named on the command line to download.

---

## Important Limitations

**OCR and extraction quality**
- OCR accuracy depends on image resolution and document condition. Low-quality scans may produce high error rates.
- PaddleOCR 2.x is targeted; PaddleOCR 3.x changed the API and is not compatible without code changes.
- Structured field extraction requires Ollama and a pulled model. Without Ollama, only raw OCR text is available.

**Visual detection**
- Stamp and signature detection are heuristic: they detect coloured blobs and handwritten-mark-like regions, not genuine stamps or authenticated signatures.
- QR decoding does not verify the issuer, cryptographic authenticity, or destination URL trust.
- False positives and false negatives are expected for visual checks.

**Risk scoring**
- The risk score is a review-priority heuristic. It is not a probability of fraud, an automated verification decision, or a legal opinion.
- A score of 0 does not mean the document is authentic. A score of 100 does not mean it is fraudulent.
- Do not use the score as the sole basis for any consequential decision.

**Public dataset evaluation**
- SROIE receipts are not general invoices. Performance on SROIE does not generalise to other invoice types.
- EPHOIE contains Chinese exam paper headers, not full academic marksheets. The two are structurally different documents.
- MIDV-500 uses academic template documents. Never substitute real personal identity documents.
- RVL-CDIP provides classification labels only; it cannot be used for OCR or field extraction benchmarking.

---

## Licence and Ethics Notice

This project is released for academic and research use. When using public datasets in evaluations, comply with each dataset's licence:

| Dataset | Licence |
|---------|---------|
| FUNSD | Non-commercial, research and educational use |
| CORD | CC BY 4.0 |
| SROIE | Hugging Face copy CC BY 4.0; ICDAR 2019 terms also apply |
| MIDV-500 | Public domain / public copyright licences; see paper |
| EPHOIE | Academic use only |
| RVL-CDIP | IIT-CDIP academic use only |

**Do not:**
- Commit downloaded dataset files to this repository.
- Use real personal identity documents in any test, benchmark, or demo.
- Interpret Doxis risk scores as automated fraud verdicts.
- Present stamp or signature detection results as proof of document authenticity.
- Use this system for mass surveillance, automated rejection of individuals, or any application where an error causes serious harm without human review.

---

## Citation

If you use Doxis in academic work, cite the public datasets you use according to their respective papers (see [`public_datasets/README.md`](public_datasets/README.md) for full references).
