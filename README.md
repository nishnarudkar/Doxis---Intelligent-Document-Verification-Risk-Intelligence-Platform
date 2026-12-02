# Doxis — Intelligent Document Verification & Risk Intelligence Platform

**A local-first platform for structured document extraction, visual element inspection, cross-field verification, and explainable review-priority scoring.**

Doxis analyses PDFs and scanned images completely on-premises—without cloud APIs, external data transmission, or mandatory LLM services. Every output is bound to the source bytes by a SHA-256 hash and validated through Pydantic v2 contracts.

---

## Table of Contents

1. [Key Capabilities](#key-capabilities)
2. [Supported Document Types & Scope](#supported-document-types--scope)
3. [System Architecture](#system-architecture)
4. [Repository Structure](#repository-structure)
5. [Quick Start](#quick-start)
6. [Installation](#installation)
7. [Usage](#usage)
8. [Module & Configuration Reference](#module--configuration-reference)
9. [Schemas & Integration Contract](#schemas--integration-contract)
10. [Explainable Risk Scoring](#explainable-risk-scoring)
11. [Public Dataset Evaluation & Benchmarks](#public-dataset-evaluation--benchmarks)
12. [Running Tests](#running-tests)
13. [Important Limitations](#important-limitations)
14. [Licence & Ethics Notice](#licence--ethics-notice)

---

## Key Capabilities

- **Page-Safe Document Ingestion** — Renders PDF pages (PyMuPDF) or loads raster images (`PNG`, `JPG`, `TIFF`) with upload size, page count, and pixel-budget guards; computes a SHA-256 hash for chain-of-custody tracking.
- **Resilient OCR & Text Fallback** — Runs PaddleOCR 2.x on a dedicated worker thread with selective 180° angle-classifier retry, falls back to Tesseract on mildly denoised grayscale images, and falls back to the PDF text layer when no OCR engine is available.
- **Deterministic + LLM Field Extraction** — Combines layout-aware label/value extraction (`label_extraction.py`) and invoice table parsing (`table_extraction.py`) with optional local Ollama extraction (`qwen2.5:7b`). Unverifiable LLM quotes, fabricated values, and values for visibly blank labels are rejected; rule/model disagreements flag fields for review.
- **Visual Element Detection** — Decodes QR codes and linear barcodes via `zxing-cpp` (with multi-sigma Gaussian smoothing and OpenCV fallback) and applies geometry-based presence heuristics for coloured stamps and handwritten signatures.
- **PDF Metadata Forensics** — Inspects creation/modification dates, producer/creator fields, page count, and encryption flags for temporal or structural anomalies.
- **Cross-Field Consistency Checks** — Verifies required fields, date validity and ordering, expiry against a reference date, invoice/marksheet arithmetic, QR payloads, and barcode IDs.
- **Explainable Review Priority** — Aggregates triggered rules into a bounded `[0, 100]` score with explicit per-rule point attribution—explicitly marked as a triage heuristic, never a fraud probability.
- **Interactive Review Dashboard** — Provides a Streamlit UI (`app.py`) with XSS-safe rendering, evidence previews, downloadable JSON reports, and local human-review status persistence.

---

## Supported Document Types & Scope

Doxis defines type-specific field schemas and consistency rules in [`config/document_fields.py`](config/document_fields.py) for six document categories:

| Document Type | Characteristic Signals |
|---|---|
| `invoice` | `invoice`, `tax invoice`, `bill to`, `subtotal`, `amount due`, `grand total` |
| `rental_agreement` | `rental agreement`, `lease agreement`, `monthly rent`, `tenant`, `landlord`, `security deposit` |
| `certificate` | `certificate`, `certify that`, `awarded to`, `hereby certifies`, `certificate number` |
| `application` | `application form`, `applicant`, `application number`, `application id`, `requested service` |
| `academic_marksheet` | `marksheet`, `statement of marks`, `grade card`, `marks obtained`, `semester`, `roll number` |
| `identity_document` | `identity card`, `passport`, `driving licence`, `date of expiry`, `nationality`, `document id` |

Documents outside these six types are categorized by `document_scope()` in [`modules/document_intelligence/classification.py`](modules/document_intelligence/classification.py):

- **`supported`** — Matched to one of the six types; full field extraction and type-specific checks apply.
- **`generic_form`** — General business or administrative form (≥5 short `Label:` or blank-line entries); general checks run while type-specific checks are skipped.
- **`unknown`** — No recognized structure; general checks and review warnings apply.

---

## System Architecture

Doxis separates **Document Intelligence** (turning raw bytes into grounded text and structured fields) from **Verification & Risk Intelligence** (inspecting visual elements, metadata, and cross-field consistency), connected through immutable Pydantic v2 contracts and orchestrated by `modules/integration/analysis.py`.

```mermaid
flowchart TB
    Input["Uploaded File Bytes (PDF / PNG / JPG / TIFF)"] --> Integration["Integration Layer (modules/integration/analysis.py)"]

    subgraph DI ["Document Intelligence (modules/document_intelligence/)"]
        direction TB
        Ingest["ingestion.py — File & Page Guards, PDF Render, SHA-256"]
        Preproc["preprocessing.py — Grayscale & Conservative NL-Means"]
        OCR["ocr.py — PaddleOCR 2.x (Thread-Isolated + Angle Retry) → Tesseract → PDF Text Layer"]
        Classify["classification.py — Keyword Signals & DocumentScope"]
        Rules["label_extraction.py & table_extraction.py — Deterministic Layout Extraction"]
        LLM["local_llm.py — Optional Ollama JSON Extraction (qwen2.5:7b)"]
        Reconcile["extraction.py — Evidence Grounding & Rule/LLM Reconciliation"]

        Ingest --> Preproc --> OCR
        OCR --> Classify
        OCR --> Rules
        OCR --> LLM
        Classify --> Reconcile
        Rules --> Reconcile
        LLM --> Reconcile
    end

    subgraph VER ["Verification & Risk Engine (modules/verification/)"]
        direction TB
        Visual["visual_detection.py & detections.py — QR/Barcode (zxing-cpp/OpenCV), Stamp & Signature Heuristics"]
        Forensics["forensics.py — PDF Metadata & Timestamp Checks"]
        Consistency["consistency.py — Required Fields, Dates, Expiry, Arithmetic, QR/Barcode Match"]
        Risk["risk.py — Weighted Review-Priority Scoring (config/risk_rules.py)"]

        Visual --> Consistency
        Forensics --> Consistency
        Consistency --> Risk
    end

    subgraph SHARED ["Shared Contracts & Config"]
        direction LR
        Schemas["schemas/ — ExtractionResult, VerificationResult, AnalysisReport"]
        Config["config/ — settings.py, document_fields.py, risk_rules.py"]
        Utils["utils/values.py — Canonical Amount, Date & Key Parsing"]
    end

    subgraph OUT ["Presentation & Persistence"]
        direction LR
        UI["app.py — Streamlit Review Dashboard"]
        JSON["Downloadable AnalysisReport JSON"]
        Reviews["modules/integration/reviews.py — Local Review Marks (reports/reviews/)"]
    end

    Integration --> Ingest
    Ingest -->|"LoadedDocument (Page Images + SHA-256)"| Visual
    Integration -->|"Original Bytes"| Forensics
    Reconcile -->|"ExtractionResult (Pydantic v2)"| Consistency
    Risk -->|"VerificationResult (Pydantic v2)"| Integration
    Integration --> UI
    Integration --> JSON
    UI --> Reviews
    SHARED -.->|"Contracts & Rules"| DI
    SHARED -.->|"Contracts & Rules"| VER
```

### Architectural Guarantees

- **Single source of truth for identity** — `ExtractionResult.source_file_hash` and `VerificationResult.source_file_hash` must match the SHA-256 digest of the input bytes; mismatched objects raise `ValueError`.
- **Fail-soft per check** — Unprocessable inputs raise `DocumentError` (`ValueError`) at ingestion, whereas downstream OCR, detector, metadata, or LLM failures are captured as structured warnings/unreadable statuses without halting remaining checks.
- **No fabricated evidence** — Deterministic label/table values are authoritative; LLM-extracted values require exact or normalized text support on the document, and visual detectors report `unreadable` on crashes rather than `missing`.

Detailed module rules and check mappings are documented in [`docs/PIPELINE.md`](docs/PIPELINE.md) and [`docs/INTEGRATION_CONTRACT.md`](docs/INTEGRATION_CONTRACT.md).

---

## Repository Structure

```text
Doxis/
│
├── app.py                                  # Streamlit review dashboard entry point
├── requirements.txt                        # Core runtime & test dependencies
├── requirements-ocr.txt                    # Optional PaddleOCR 2.x + CPU PaddlePaddle pins
├── requirements-eval.txt                   # Optional dataset downloads + synthetic dataset generator
│
├── config/
│   ├── settings.py                         # File limits, paths, Ollama URL & model
│   ├── document_fields.py                  # Field definitions & labels per DocumentType
│   └── risk_rules.py                       # Review-priority rule weights & thresholds
│
├── schemas/
│   ├── common.py                           # DocumentType, CheckStatus, BoundingBox, EvidenceSpan
│   ├── extraction.py                       # PageExtraction, ExtractedField, ExtractionResult
│   ├── verification.py                     # DetectionResult, ForensicMetadata, VerificationResult
│   └── report.py                           # Unified AnalysisReport schema
│
├── modules/
│   ├── document_intelligence/              # Ingestion, OCR, classification & extraction
│   │   ├── ingestion.py                    # File validation, PDF rendering, SHA-256 hashing
│   │   ├── preprocessing.py                # Conservative grayscale + NL-means denoising
│   │   ├── ocr.py                          # PaddleOCR 2.x / Tesseract orchestration & rotation
│   │   ├── classification.py               # Keyword classifier & DocumentScope
│   │   ├── label_extraction.py             # Layout-based label/value & blank-field detection
│   │   ├── table_extraction.py             # Invoice table parsing & row arithmetic checks
│   │   ├── local_llm.py                    # Stdlib-only Ollama HTTP client
│   │   ├── extraction.py                   # Evidence validation & rule/LLM reconciliation
│   │   └── pipeline.py                     # run_document_intelligence() orchestrator
│   │
│   ├── verification/                       # Visual, forensic, consistency & risk checks
│   │   ├── detections.py                   # Adapter from visual_detection dicts to schemas
│   │   ├── forensics.py                    # PDF metadata & date-order checks
│   │   ├── consistency.py                  # Cross-field, date, arithmetic & code checks
│   │   ├── risk.py                         # Configurable weighted risk assessment
│   │   └── engine.py                       # run_verification() orchestrator
│   │
│   ├── integration/                        # Unified pipeline & review persistence
│   │   ├── analysis.py                     # analyze_document() -> AnalysisReport
│   │   └── reviews.py                      # Local JSON review-mark storage
│   │
│   ├── document_processor.py               # Low-level PDF/image loader used by ingestion
│   ├── visual_detection.py                 # QR/barcode (zxing-cpp/OpenCV), stamp & signature detectors
│   └── (image_preprocessing.py, ocr_engine.py, validation_engine.py, risk_assessment.py)
│                                           # Legacy v1 prototype modules (unused by app.py)
│
├── utils/
│   └── values.py                           # Canonical amount, date, text & field-key parsing
│
├── public_datasets/                        # Optional public benchmark adapters & evaluators
│   ├── adapters/                           # FUNSD, SROIE, CORD, MIDV-500, EPHOIE, RVL-CDIP
│   ├── normalization/                      # Unified sample schema & normalizers
│   ├── evaluation/                         # Metrics, predictors, runner & report generator
│   └── config/datasets.yaml                # Dataset registry & licence metadata
│
├── scripts/                                # Dataset download, preparation & benchmark runners
├── docs/
│   ├── PIPELINE.md                         # Detailed pipeline rules, statuses & limitations
│   └── INTEGRATION_CONTRACT.md             # Inter-module Pydantic schema contract
│
├── tests/                                  # Offline pytest suite (no network/LLM required)
├── sample_documents/                       # Synthetic test documents
├── data/                                   # Runtime staging & local test fixtures
├── datasets/                               # Downloaded public datasets (git-ignored)
└── reports/                                # Generated evaluation reports & review marks (git-ignored)
```

---

## Quick Start

```powershell
# 1. Clone the repository
git clone https://github.com/nishnarudkar/Doxis---Intelligent-Document-Verification-Risk-Intelligence-Platform.git
cd Doxis---Intelligent-Document-Verification-Risk-Intelligence-Platform

# 2. Create and activate a Python virtual environment (Python 3.12 recommended)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Install core and OCR dependencies (without OCR, scans and photos fall back to Tesseract or the PDF text layer)
pip install -r requirements.txt -r requirements-ocr.txt

# 4. Launch the Streamlit dashboard
streamlit run app.py
```

Open `http://localhost:8501` in your browser and upload a PDF, PNG, JPG, or TIFF file to run the pipeline.

---

## Installation

### Core Dependencies (`requirements.txt`)

```powershell
pip install -r requirements.txt
```

| Package | Version | Purpose |
|---|---|---|
| `streamlit` | `>=1.50` | Interactive review dashboard (`app.py`) |
| `pymupdf` | `>=1.24` | PDF page rendering, text-layer & metadata inspection |
| `opencv-python-headless` | `>=4.9` | Image preprocessing, deskewing & visual detection |
| `numpy` | `>=1.26` | Numerical array operations |
| `Pillow` | `>=10.0` | Raster image loading & format handling |
| `pytesseract` | `>=0.3.10` | Python wrapper for Tesseract OCR fallback |
| `zxing-cpp` | `>=2.2` | QR code & linear barcode decoding (falls back to OpenCV if absent) |
| `pydantic` | `>=2.7,<3.0` | Schema validation & JSON serialization |
| `pandas` | `>=2.2` | Table display in the Streamlit dashboard (required by Streamlit; not imported by Doxis code) |
| `pytest` | `>=8.0` | Automated test runner |
| `pyyaml` | `>=6.0` | Dataset registry configuration (`datasets.yaml`) |

### Optional: Evaluation Tools (`requirements-eval.txt`)

```powershell
pip install -r requirements-eval.txt
```

| Package | Version | Purpose |
|---|---|---|
| `datasets` | `>=2.19` | Downloads of SROIE, CORD and RVL-CDIP from Hugging Face |
| `python-barcode` | `>=0.15` | Code 128 barcodes in `scripts/generate_dataset.py` |

The app and the tests do not need them. FUNSD downloads without them.

### Optional: Tesseract OCR (Fallback Engine)

`pytesseract` requires the native Tesseract binary on your system `PATH`:

- **Windows:** Install from [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and add the install folder to `PATH`.
- **macOS:** `brew install tesseract`
- **Ubuntu / Debian:** `sudo apt install tesseract-ocr`

Verify with `tesseract --version`.

### Optional: PaddleOCR 2.x (Recommended Primary OCR)

```powershell
pip install -r requirements-ocr.txt
```

`requirements-ocr.txt` pins `paddleocr>=2.7,<3.0`, `paddlepaddle>=3.0,<3.1` (CPU runtime tested on Python 3.12 on Windows), and `setuptools<81`. For GPU environments, install the matching PaddlePaddle build from the [official installation guide](https://www.paddlepaddle.org.cn/en/install/quick) before installing `paddleocr`. If PaddleOCR is unavailable, Doxis automatically falls back to Tesseract or the PDF text layer.

### Optional: Local Ollama Server (LLM Field Extraction)

```bash
ollama pull qwen2.5:7b
ollama serve
```

Set `DOXIS_OLLAMA_MODEL` to override the default model (`qwen2.5:7b`). When Ollama is not running (or `use_llm=False`), deterministic label extraction, table parsing, classification, and all verification checks continue to operate normally.

---

## Usage

### Streamlit Dashboard

```powershell
streamlit run app.py
```

For a single uploaded file (up to 20 MB and 30 pages), the dashboard surfaces:
- Document classification and scope notice (flagging generic forms or unknown documents)
- Verification findings grouped into **Inconsistencies**, **Warnings**, and **Other Checks**
- Explainable review-priority score with rule-level point breakdown
- Extracted fields and invoice line items with page/quote evidence
- Extracted text with per-page OCR confidence, page previews, JSON report download, and local review-mark persistence

### Programmatic API

**Full end-to-end analysis (`AnalysisReport`):**

```python
from modules.integration.analysis import analyze_document

with open("invoice.pdf", "rb") as fh:
    content = fh.read()

analysis = analyze_document(
    content=content,
    filename="invoice.pdf",
    expected_elements=("qr", "signature"),
    use_llm=False,  # Set True when Ollama is running locally
)

print(analysis.report.review_recommendation)
print(analysis.report.review_actions)      # one step per finding, inconsistencies first
print(analysis.report.verification.risk_assessment.model_dump())
```

**Document Intelligence stage only (`ExtractionResult`):**

```python
from modules.document_intelligence.pipeline import run_document_intelligence

document, extraction = run_document_intelligence(
    content=content,
    filename="invoice.pdf",
    use_paddle=True,
    use_gpu=False,
    use_llm=False,
)

print(extraction.document_type, extraction.extracted_fields.keys())
```

---

## Module & Configuration Reference

### Core Modules

| Module | Entry Point / Key Symbols | Responsibility |
|---|---|---|
| `modules/document_intelligence/pipeline.py` | `run_document_intelligence()` | Orchestrates ingestion, OCR/text-layer selection, rotation, classification & extraction |
| `modules/document_intelligence/table_extraction.py` | `extract_table_fields()`, `row_problems()` | Extracts invoice line items & footer totals from column geometry; checks `qty × unit_price` |
| `modules/verification/engine.py` | `run_verification()` | Runs visual detectors, PDF forensics, consistency checks & risk scoring |
| `modules/visual_detection.py` | `detect_qr()`, `detect_barcode()`, `detect_stamp_presence()`, `detect_signature_presence()` | `zxing-cpp` / OpenCV decoding and geometric ink heuristics |
| `modules/integration/analysis.py` | `analyze_document()`, `build_report()` | Combines `ExtractionResult` and `VerificationResult` into `AnalysisReport` |
| `modules/integration/reviews.py` | Review mark load/save helpers | Persists human review notes locally in `reports/reviews/` |

### Central Settings (`config/settings.py`)

| Setting | Default | Description |
|---|---|---|
| `MAX_UPLOAD_MB` | `20` | Maximum accepted upload size in megabytes |
| `MAX_PAGES` | `30` | Maximum PDF pages processed per document |
| `MAX_PAGE_PIXELS` | `60_000_000` | Pixel ceiling per rendered page |
| `SUPPORTED_EXTENSIONS` | `.pdf .png .jpg .jpeg .tif .tiff` | Accepted input formats |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `OLLAMA_TEXT_MODEL` | `qwen2.5:7b` (`DOXIS_OLLAMA_MODEL`) | Model used for optional structured extraction |

---

## Schemas & Integration Contract

All inter-module communication uses strict Pydantic v2 models defined in `schemas/` and governed by [`docs/INTEGRATION_CONTRACT.md`](docs/INTEGRATION_CONTRACT.md):

- **`ExtractionResult`** (`schemas/extraction.py`) — Filename, `source_file_hash`, `document_type`, `page_count`, `extracted_fields` (`ExtractedField` with `value`, `confidence`, `page_number`, `evidence` spans, `needs_review`), `pages`, `raw_text`, and `warnings`.
- **`VerificationResult`** (`schemas/verification.py`) — `source_file_hash`, `detections` (`DetectionResult`), `forensics` (`ForensicMetadata`), `checks` (`VerificationCheck`), `risk_assessment` (`RiskAssessment` with `is_fraud_probability=False`), and `warnings`.
- **`AnalysisReport`** (`schemas/report.py`) — Combined payload linking `ExtractionResult`, `VerificationResult`, UTC timestamp, `review_recommendation` and `review_actions` (one step per finding; schema 1.1).

Key invariants: 1-based page numbers, original-page pixel bounding boxes, `[0.0, 1.0]` model confidence bounds, explicit `CheckStatus.MISSING` / `CheckStatus.UNREADABLE` states (no silent fabrication), and `model.model_dump(mode="json")` serialization.

---

## Explainable Risk Scoring

The risk score (`0–100`) ranks documents for human triage based on triggered verification checks in [`config/risk_rules.py`](config/risk_rules.py). Each unique `rule_id` contributes its points at most once.

### Score Bands (`RISK_THRESHOLDS`)

| Band | Score Range | Guidance |
|---|---|---|
| Low | `0–24` | Few or no review indicators found |
| Moderate | `25–49` | Some indicators present; review recommended |
| High | `50–74` | Multiple indicators; escalate for review |
| Critical | `75–100` | High concentration of indicators; prioritize human review |

### Configured Rules (`RISK_RULES`)

| Rule ID | Points | Severity | Trigger Condition |
|---|---|---|---|
| `qr_data_mismatch` | 25 | High | QR payload contradicts extracted document fields |
| `arithmetic_mismatch` | 25 | High | Invoice totals or marksheet totals fail arithmetic check |
| `document_text_unreadable` | 25 | Medium | No readable text could be extracted from the document |
| `cross_field_date_mismatch` | 25 | High | Inconsistent chronological ordering across document dates |
| `invalid_date` | 25 | High | Unparseable or invalid calendar date in a date field |
| `document_expired` | 25 | High | Document expiry/end date precedes the reference date |
| `required_field_missing` | 10 | Medium | Required field label printed without a value |
| `required_qr_not_detected` / `required_qr_unreadable` | 10 | Medium | Expected QR code absent or detector failed |
| `required_barcode_not_detected` / `required_barcode_unreadable` | 10 | Medium | Expected barcode absent or detector failed |
| `required_stamp_not_detected` / `required_stamp_unreadable` | 10 | Medium | Expected stamp absent or detector failed |
| `required_signature_not_detected` / `required_signature_unreadable` | 10 | Medium | Expected signature absent or detector failed |
| `critical_field_low_confidence` | 10 | Medium | Reserved low-confidence rule for critical fields |
| `metadata_review_indicator` | 5 | Low | PDF metadata anomaly (future date, mod < creation, parse error) |
| `qr_unreadable` | 5 | Low | Present QR code could not be decoded |
| `barcode_differs` | 5 | Low | Decoded barcode payload differs from expected document ID |
| `required_field_not_located` | 5 | Low | Required field could not be located on the page |
| `field_needs_review` | 5 | Low | Extracted field flagged for review (disagreement or weak evidence) |
| `ocr_confidence_low` | 5 | Low | Mean OCR confidence below threshold |
| `document_type_unknown` | 5 | Low | Document type resolved to `general` |

---

## Public Dataset Evaluation & Benchmarks

Doxis includes an evaluation harness for six public document benchmarks (`FUNSD`, `SROIE`, `CORD`, `MIDV-500`, `EPHOIE`, `RVL-CDIP`) plus synthetic verification benchmarks. See [`public_datasets/README.md`](public_datasets/README.md) for dataset setup, licences, and baseline numbers.

```powershell
# Self-test the evaluation pipeline (requires FUNSD prepared locally)
python scripts/evaluate_public_datasets.py --datasets funsd --predictor echo

# Download & prepare FUNSD (SROIE, CORD and RVL-CDIP need: pip install -r requirements-eval.txt)
python scripts/download_public_datasets.py --datasets funsd
python scripts/prepare_public_datasets.py --datasets funsd
python scripts/evaluate_public_datasets.py --datasets funsd --predictor doxis --max-samples 20

# Synthetic benchmark & 300-invoice verification benchmark
python scripts/evaluate_synthetic_benchmark.py --root path/to/doxis_benchmark_v1
python scripts/evaluate_invoice_benchmark.py --root path/to/checkout
```

Reports are written to `reports/public_datasets/<dataset>/` in JSON, CSV, and Markdown formats.

---

## Running Tests

```powershell
.venv\Scripts\Activate.ps1
python -m pytest tests/ -v
```

All tests run offline without a live Ollama server, network access, or downloaded public datasets:

| Test Suite | Coverage |
|---|---|
| `tests/test_schemas.py` | Pydantic schema constraints, bounding boxes, contract shapes |
| `tests/test_document_intelligence.py` | Classifier, extraction, ingestion validation |
| `tests/test_document_pipeline.py` | Ingestion guards, OCR fallback, angle-classifier retry, thread isolation, rule/LLM reconciliation |
| `tests/test_table_extraction.py` | Invoice tables, line-item arithmetic checks, document scope, weak title signals |
| `tests/test_receipts.py` | Receipt classification, colonless/OCR-noisy labels, totals, date-time parsing |
| `tests/test_visual_detection.py` | QR, barcode, stamp, and signature presence detectors |
| `tests/test_verification.py` | Consistency checks, PDF forensics, risk scoring, unified report, review marks |
| `tests/test_dashboard.py` | Streamlit dashboard rendering, XSS safety, review persistence |
| `tests/test_dataset_adapters.py` | Public dataset adapters with temporary-directory fixtures |
| `tests/test_normalization.py` | Text, date, amount, and label normalization |
| `tests/test_public_dataset_pipeline.py` | Dataset downloader, predictors, evaluation runner, report writer |
| `tests/test_real_documents.py` | Real-document label drafting, validation, scoring, and gitignore rules |
| `tests/test_evaluation.py` | CER/WER, extraction F1, classification metrics, IoU |
| `tests/test_invoice_benchmark.py` | 300-invoice benchmark evaluator |
| `tests/test_synthetic_benchmark.py` | Synthetic benchmark evaluator |

---

## Important Limitations

- **OCR & Extraction** — Accuracy depends on scan DPI and legibility. PaddleOCR 2.x is targeted (3.x is not compatible without API updates). Without Ollama, extraction relies on deterministic label and table rules.
- **Tables & Forms** — `table_extraction.py` handles a single item table with explicit `Description` and `Amount` headers on one page; multi-page or header-less tables are not extracted. Layout-extracted rows with quantity, unit price, and amount are checked via `arithmetic_mismatch` (`Line item N`, contributing 25 risk points when certain or `needs_review` when the table is uncertain).
- **Visual Detection** — Stamp and signature detectors are presence heuristics only (see [`docs/PIPELINE.md`](docs/PIPELINE.md) for known recall/false-positive limits and the signature-over-stamp overlap case). QR/barcode decoding does not verify cryptographic signatures or issuer identity.
- **Risk Score Interpretation** — A score of `0` does not prove authenticity, and a high score does not prove fraud. Always pair findings with human review.
- **Public Benchmarks** — SROIE receipts, EPHOIE headers, MIDV-500 templates, and RVL-CDIP labels represent narrow domains and must not be conflated with general production performance or real identity documents.

---

## Licence & Ethics Notice

Released for **academic and research use**. When running public dataset evaluations, adhere to each dataset's licence terms (`FUNSD`: non-commercial research/education; `CORD`: CC BY 4.0; `SROIE`: CC BY 4.0 / ICDAR 2019; `MIDV-500`: public domain / copyright per paper; `EPHOIE` & `RVL-CDIP`: academic use only).

**Prohibited uses:**
- Do not commit downloaded datasets or real personal identity documents to this repository.
- Do not represent Doxis risk scores, visual detections, or LLM outputs as automated fraud verdicts or proof of authenticity.
- Do not deploy this system for automated adverse decisions affecting individuals without qualified human review.
