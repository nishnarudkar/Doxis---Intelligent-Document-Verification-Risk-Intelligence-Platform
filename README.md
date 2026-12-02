<div align="center">

# 🛡️ DOXIS

### Intelligent Document Verification & Risk Intelligence Platform

**Turning document processing into intelligent, explainable verification.**

*A local-first, AI-powered platform for document intelligence, visual verification, PDF forensics, and explainable risk assessment.*

<br/>

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-e92063)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)
![Tests](https://img.shields.io/badge/Tests-513%20Passed-success)
![Deployment](https://img.shields.io/badge/Deployment-Local--First-blueviolet)
![Human in the loop](https://img.shields.io/badge/Decision-Human--in--the--Loop-orange)

<br/>

[Overview](#-overview) •
[Features](#-key-features) •
[How It Works](#-how-it-works-step-by-step) •
[System Design](#-system-design) •
[Quick Start](#-quick-start) •
[Dataset](#-synthetic-invoice-dataset) •
[Limitations](#-important-limitations)

</div>

---

## 📑 Table of Contents

1. [Overview](#-overview)
2. [Key Features](#-key-features)
3. [Supported Document Categories](#-supported-document-categories)
4. [How It Works (Step by Step)](#-how-it-works-step-by-step)
5. [System Design](#-system-design)
6. [Technology Stack](#-technology-stack)
7. [Synthetic Invoice Dataset](#-synthetic-invoice-dataset)
8. [Public Dataset Evaluation](#-public-dataset-evaluation-infrastructure)
9. [Repository Structure](#-repository-structure)
10. [Quick Start](#-quick-start)
11. [Optional Integrations](#-optional-integrations)
12. [Running Tests](#-running-tests)
13. [Risk Assessment Methodology](#-risk-assessment-methodology)
14. [Important Limitations](#-important-limitations)
15. [Team & Contributions](#-team--contributions)
16. [Development Workflow](#-development-workflow)
17. [Roadmap](#-roadmap)
18. [Licence & Ethical Use](#-licence--ethical-use)

---

## 🔎 Overview

**DOXIS (Document Verification and Risk Intelligence Platform)** is a modular, local-first system that automates and assists document verification.

It processes PDFs and images through **two intelligence layers**:

| Layer | What it does |
| ----- | ------------ |
| 🧠 **Document Intelligence** | Extracts text, classifies documents, identifies structured fields |
| 🕵️ **Verification & Risk Intelligence** | Detects visual elements, checks consistency, analyses PDF metadata, produces explainable review-priority scores |

DOXIS combines **OCR + computer vision + local LLM extraction + rule-based validation + forensic indicators** in one unified workflow.

### ❌ The Problem

Manual verification means inspecting, by eye:

- Extracted document information
- QR codes and barcodes
- Stamps and signatures
- Dates, amounts, and identifiers
- PDF metadata and file properties
- Mismatches between printed text and encoded data

This is **slow, repetitive, and inconsistent**.

### ✅ The Solution

DOXIS gives reviewers one platform that:

- Extracts structured information automatically
- Identifies the document type
- Detects QR codes, barcodes, stamp-like and signature-like marks
- Cross-checks fields, dates, amounts, QR and barcode data
- Flags unusual PDF metadata
- Produces **explainable** risk assessments
- Supports human review through an interactive dashboard

> ⚠️ **Important:** DOXIS is a **decision-support system**. It does **not** certify a document as genuine or fraudulent. Its score represents **review priority, not fraud probability.**

---

## ✨ Key Features

| Area | Feature | Description |
| ---- | ------- | ----------- |
| 📥 Ingestion | Document Ingestion | PDF/image upload, validation, page rendering, SHA-256 hashing |
| 🔤 OCR | OCR Processing | PaddleOCR with Tesseract fallback |
| 🏷️ Intelligence | Classification | Transparent keyword-based classification with confidence |
| 🧾 Intelligence | Structured Extraction | Rules + optional local Ollama LLM |
| 🔗 Intelligence | Evidence Validation | Extracted values checked against OCR evidence |
| 🔳 Verification | QR Detection | Detect, decode, and inspect payloads |
| 📊 Verification | Barcode Detection | Detect and decode barcodes |
| 🟣 Verification | Stamp Detection | Heuristic detection of coloured stamp-like regions |
| ✍️ Verification | Signature Detection | Heuristic detection of handwritten-mark candidates |
| 🧬 Forensics | PDF Forensics | Metadata, dates, producer, encryption, file properties |
| ⚖️ Validation | Consistency Validation | Cross-field, date, amount, QR, barcode checks |
| 🎯 Risk | Risk Assessment | Rule-based, explainable review-priority scoring |
| 👤 Review | Human Review | Review findings and record human review marks |
| 📤 Output | Reporting | Structured JSON reports + Streamlit dashboard |
| 🧪 Evaluation | Dataset Evaluation | Public-dataset adapters + synthetic benchmark |

---

## 📂 Supported Document Categories

| Document Type | Example Information |
| ------------- | ------------------- |
| 🧾 Invoice | Invoice number, amount, subtotal, tax, date |
| 🏠 Rental Agreement | Tenant, landlord, monthly rent, agreement dates |
| 🎓 Certificate | Certificate number, recipient, issue date |
| 📝 Application Form | Applicant details, application number, requested service |
| 📚 Academic Marksheet | Roll number, semester, marks, total |
| 🪪 Identity Document | Identity number, name, date of expiry |

Classification uses transparent keyword signals and returns a confidence estimate. Ambiguous results can be flagged for review.

---

## 🚀 How It Works (Step by Step)

```mermaid
flowchart LR
    S1["1️⃣ Ingest"] --> S2["2️⃣ Preprocess"]
    S2 --> S3["3️⃣ OCR"]
    S3 --> S4["4️⃣ Classify"]
    S4 --> S5["5️⃣ Extract"]
    S5 --> S6["6️⃣ Visual Detect"]
    S6 --> S7["7️⃣ Verify & Score"]
    S7 --> S8["8️⃣ Review"]
```

### Step 1 — Ingest & Fingerprint
Upload a PDF or image. DOXIS validates the file, renders PDF pages, and computes a **SHA-256 hash** that follows the document through the entire pipeline for traceability.

### Step 2 — Preprocess
Pages are converted to grayscale and conservatively denoised to prepare them for OCR without destroying detail.

### Step 3 — OCR
**PaddleOCR** extracts text blocks, bounding boxes, and confidence scores. If it is unavailable, **Tesseract** takes over automatically.

### Step 4 — Classify
Keyword signals decide the document category (invoice, certificate, marksheet, etc.) and produce a confidence value plus warnings for ambiguous cases.

### Step 5 — Extract Structured Fields
Rules and label/value extraction pull out named fields; invoice tables get dedicated handling. An **optional local Ollama LLM** can assist, and every extracted value is **validated against OCR evidence**.

### Step 6 — Detect Visual Elements
OpenCV and ZXing-C++ find and decode **QR codes and barcodes**, and heuristics locate **stamp-like** and **signature-like** regions, each with coordinates.

### Step 7 — Verify, Analyse & Score
- **Consistency checks:** missing fields, date logic, amount logic, QR-vs-printed data, barcode-vs-identifier
- **PDF forensics:** creation/modification dates, creator/producer, page count, encryption
- **Risk engine:** every finding adds a configured weight to the review-priority score, with explanation

### Step 8 — Report & Human Review
Everything is merged into one **Unified Analysis Report (JSON)** and shown in the Streamlit dashboard, where a human reviewer inspects findings and records the final decision.

---

## 🏗️ System Design

### 1. Layered Architecture

DOXIS is a modular, layered system. The two intelligence layers are independent and connected only through typed Pydantic contracts.

```mermaid
flowchart TB
    subgraph PRESENTATION["🖥️ Presentation Layer"]
        UI["Streamlit Dashboard"]
        REVIEW["Human Review Workflow"]
    end

    subgraph ORCH["🔌 Integration & Orchestration Layer"]
        INT["Analysis Orchestrator"]
        SCHEMA["Pydantic v2 Data Contracts"]
        REPORT["Unified Analysis Report"]
    end

    subgraph DI["🧠 Document Intelligence"]
        ING["Ingestion"]
        PRE["Preprocessing"]
        OCR["OCR Engine"]
        CLS["Classification"]
        EXT["Structured Extraction"]
        LLM["Local Ollama LLM"]
    end

    subgraph VR["🕵️ Verification & Risk Intelligence"]
        VIS["Visual Detection"]
        QR["QR / Barcode"]
        MARK["Stamp / Signature"]
        FOR["PDF Forensics"]
        CON["Consistency Validation"]
        RISK["Explainable Risk Engine"]
    end

    subgraph CFG["⚙️ Configuration"]
        SET["settings.py"]
        RULES["risk_rules.py"]
        FIELDS["document_fields.py"]
    end

    UI --> INT
    INT --> ING --> PRE --> OCR
    OCR --> CLS
    OCR --> EXT
    EXT <--> LLM
    EXT --> SCHEMA
    ING --> SCHEMA
    SCHEMA --> VIS
    VIS --> QR
    VIS --> MARK
    SCHEMA --> FOR
    QR --> CON
    MARK --> CON
    FOR --> CON
    CON --> RISK
    RISK --> REPORT
    REPORT --> UI
    UI --> REVIEW

    RULES -.-> RISK
    FIELDS -.-> EXT
    SET -.-> OCR
    SET -.-> LLM
```

### 2. End-to-End Request Flow

```mermaid
sequenceDiagram
    autonumber
    actor U as Reviewer
    participant UI as Streamlit UI
    participant ORC as Orchestrator
    participant DI as Document Intelligence
    participant VR as Verification Engine
    participant RK as Risk Engine

    U->>UI: Upload PDF / Image
    UI->>ORC: Submit file
    ORC->>DI: Validate, hash, render pages
    DI->>DI: Preprocess then OCR then Classify
    DI->>DI: Extract fields with evidence validation
    DI-->>ORC: ExtractionResult with SHA-256
    ORC->>VR: Extracted fields and page images
    VR->>VR: QR, barcode, stamp, signature detection
    VR->>VR: PDF forensics
    VR->>VR: Consistency validation
    VR-->>RK: Findings
    RK->>RK: Apply configured rules and weights
    RK-->>ORC: Score, category, explanations
    ORC-->>UI: Unified Analysis Report
    UI-->>U: Findings and review priority
    U->>UI: Record human review mark
```

### 3. Data Contracts (Typed Interfaces)

Components never share internal state. They exchange validated Pydantic models:

```mermaid
flowchart LR
    A["schemas/common.py<br/>shared types"] --> B["schemas/extraction.py<br/>fields, evidence, OCR"]
    A --> C["schemas/verification.py<br/>detections, findings"]
    B --> D["schemas/report.py<br/>UnifiedAnalysisReport"]
    C --> D
```

| Contract | Produced by | Consumed by |
| -------- | ----------- | ----------- |
| Extraction result (fields + evidence + hash) | Document Intelligence | Verification Engine |
| Verification result (detections + findings) | Verification Engine | Risk Engine |
| Unified analysis report | Integration layer | Dashboard, JSON export |

Full details: [`docs/INTEGRATION_CONTRACT.md`](docs/INTEGRATION_CONTRACT.md) and [`docs/PIPELINE.md`](docs/PIPELINE.md).

### 4. Verification & Risk Engine Design

```mermaid
flowchart TD
    subgraph SIGNALS["Signals"]
        A["Missing required fields"]
        B["Low-confidence critical fields"]
        C["QR payload mismatch"]
        D["QR / barcode unreadable"]
        E["Date and amount inconsistency"]
        F["Metadata review indicators"]
        G["Stamp / signature not detected"]
    end

    A & B & C & D & E & F & G --> R["Rule Matcher<br/>config/risk_rules.py"]
    R --> DD["Duplicate-contribution guard"]
    DD --> SUM["Sum weights<br/>capped at 100"]
    SUM --> CAT{"Score range"}
    CAT -->|0 – 24| L["🟢 Low"]
    CAT -->|25 – 49| M["🟡 Moderate"]
    CAT -->|50 – 74| H["🟠 High"]
    CAT -->|75 – 100| C2["🔴 Critical"]
    SUM --> EXPL["Human-readable explanation<br/>with rule attribution"]
```

### 5. Graceful Degradation (Fallback Strategy)

DOXIS is designed so that optional components never block the core pipeline.

```mermaid
flowchart LR
    P["PaddleOCR"] -->|unavailable| T["Tesseract OCR"]
    O["Ollama LLM extraction"] -->|server not running| R["Rule-based extraction"]
    Z["ZXing-C++ decoder"] -.->|complements| CV["OpenCV decoder"]
```

| Component | Preferred | Fallback |
| --------- | --------- | -------- |
| OCR | PaddleOCR | Tesseract |
| Field extraction | Rules + local LLM | Rules only |
| QR / barcode decoding | ZXing-C++ | OpenCV-based decoding |

### 6. Deployment View (Local-First)

```mermaid
flowchart LR
    subgraph MACHINE["💻 User Machine — no mandatory cloud"]
        B["Browser<br/>localhost:8501"] --> ST["Streamlit App"]
        ST --> CORE["DOXIS Pipeline"]
        CORE --> OCRL["PaddleOCR / Tesseract"]
        CORE --> OLL["Ollama Server<br/>optional"]
        CORE --> FS[("Local Files<br/>reports and data")]
    end
```

### 7. Key Design Decisions

| Principle | How DOXIS applies it |
| --------- | -------------------- |
| **Modularity** | Each module has one responsibility |
| **Separation of concerns** | Extraction and verification are independent |
| **Typed contracts** | Pydantic v2 models between all components |
| **Traceability** | SHA-256 ties every result to the original file |
| **Explainability** | Every finding carries rule attribution and explanation |
| **Local-first** | Core processing runs without cloud services |
| **Human-in-the-loop** | Final decisions always remain with a reviewer |
| **Configurability** | Rules, weights, and thresholds live in `config/` |

---

## 🧰 Technology Stack

| Category | Technologies |
| -------- | ------------ |
| Language | Python |
| Dashboard | Streamlit |
| Computer Vision | OpenCV |
| QR / Barcode | ZXing-C++ |
| OCR | PaddleOCR, Tesseract |
| Local LLM | Ollama |
| Data Validation | Pydantic v2 |
| PDF Processing | PyMuPDF |
| Image Processing | OpenCV, NumPy, Pillow |
| Datasets | Hugging Face Datasets *(optional)* |
| Testing | Pytest |
| Version Control | Git, GitHub |

---

## 🧪 Synthetic Invoice Dataset

DOXIS ships with a **controlled synthetic dataset** generated in Python, with no real personal or financial documents.

### Statistics

**Total documents: 300**

| Category | Documents |
| -------- | --------: |
| ✅ Valid invoices | 80 |
| QR missing / unreadable | 35 |
| QR mismatch | 35 |
| Barcode missing / unreadable | 25 |
| Stamp missing / unclear | 30 |
| Signature missing / unclear | 30 |
| Metadata anomalies | 25 |
| Field inconsistencies | 25 |
| Multiple issues | 15 |
| **Total** | **300** |

### Generation Workflow

```mermaid
flowchart LR
    A["Define scenarios"] --> B["Canonical fields"]
    B --> C["Printed and QR fields"]
    C --> D["Inject controlled anomalies"]
    D --> E["Generate PDFs"]
    E --> F["Ground-truth JSON"]
    F --> G["SHA-256 hashes"]
    G --> H["Dataset manifest"]
    H --> I["Integrity validation"]
```

### Structure

```text
data/
├── test_samples/
│   ├── valid/
│   ├── qr_missing/
│   ├── qr_mismatch/
│   ├── barcode_missing/
│   ├── stamp_missing/
│   ├── signature_missing/
│   ├── metadata_anomalies/
│   ├── field_inconsistencies/
│   └── multiple_issues/
├── ground_truth.json
├── dataset_manifest.json
├── generation_report.txt
└── mock_extraction/
    └── mock_extraction.json
```

### Ground Truth

Every document has a record with: identifier, category, canonical values, printed values, QR values, expected detection flags, intentional issues, expected review indicators, and SHA-256 hash. Labels are kept **separate from the pipeline** for independent evaluation.

### Integrity Results

| Validation | Result |
| ---------- | -----: |
| Total records checked | 300 |
| Missing files | 0 |
| SHA-256 mismatches | 0 |
| Integrity errors | 0 |

> **Note:** Integrity validation confirms files match recorded hashes. It does **not** measure detection accuracy or real-world fraud detection.

---

## 📊 Public Dataset Evaluation Infrastructure

An optional framework with adapters and utilities for six public datasets:

| Dataset | Primary Task |
| ------- | ------------ |
| FUNSD | Form understanding, key-value extraction |
| SROIE | Receipt OCR and information extraction |
| CORD | Receipt semantic parsing |
| MIDV-500 | Identity-document analysis |
| EPHOIE | Exam-paper header extraction |
| RVL-CDIP | Document classification |

<details>
<summary><strong>📏 Implemented metrics (click to expand)</strong></summary>

**OCR:** Character Error Rate (CER), Word Error Rate (WER)

**Field Extraction:** Exact Match, Normalised Exact Match, Precision, Recall, F1-score, Token F1

**Classification:** Accuracy, Macro Precision, Macro Recall, Macro F1, Confusion Matrix

**Bounding Box Detection:** IoU, Detection Precision, Detection Recall, Detection F1

</details>

The evaluation infrastructure is separate from the 300-document synthetic dataset. Having an adapter does **not** mean every dataset has been downloaded or evaluated. See [`public_datasets/README.md`](public_datasets/README.md).

---

## 🗂️ Repository Structure

```text
Doxis/
│
├── app.py                         # Streamlit entry point
├── requirements.txt
├── requirements-ocr.txt
│
├── config/
│   ├── settings.py                # OCR, LLM, app settings
│   ├── risk_rules.py              # Risk rules, weights, thresholds
│   └── document_fields.py         # Per-document field definitions
│
├── schemas/                       # Pydantic data contracts
│   ├── common.py
│   ├── extraction.py
│   ├── verification.py
│   └── report.py
│
├── modules/
│   ├── document_intelligence/
│   │   ├── ingestion.py
│   │   ├── preprocessing.py
│   │   ├── ocr.py
│   │   ├── classification.py
│   │   ├── extraction.py
│   │   ├── label_extraction.py
│   │   ├── table_extraction.py
│   │   ├── local_llm.py
│   │   └── pipeline.py
│   │
│   ├── verification/
│   │   ├── detections.py
│   │   ├── engine.py
│   │   ├── consistency.py
│   │   ├── forensics.py
│   │   └── risk.py
│   │
│   └── integration/
│       ├── analysis.py
│       └── reviews.py
│
├── public_datasets/
│   ├── adapters/
│   ├── normalization/
│   ├── evaluation/
│   └── config/
│
├── scripts/
│   ├── generate_dataset.py
│   ├── evaluate_invoice_benchmark.py
│   ├── evaluate_synthetic_benchmark.py
│   ├── download_public_datasets.py
│   ├── prepare_public_datasets.py
│   └── evaluate_public_datasets.py
│
├── data/
│   ├── test_samples/
│   ├── ground_truth.json
│   └── dataset_manifest.json
│
├── tests/
└── docs/
    ├── INTEGRATION_CONTRACT.md
    └── PIPELINE.md
```

---

## ⚡ Quick Start

> **Prerequisite:** Python 3.10+

**Step 1 — Clone the repository**

```powershell
git clone https://github.com/nishnarudkar/Doxis---Intelligent-Document-Verification-Risk-Intelligence-Platform.git
cd Doxis---Intelligent-Document-Verification-Risk-Intelligence-Platform
```

**Step 2 — Create a virtual environment**

```powershell
python -m venv myenv
.\myenv\Scripts\Activate.ps1
```

**Step 3 — Install dependencies**

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Step 4 — Run the app**

```powershell
streamlit run app.py
```

**Step 5 — Open the dashboard**

```text
http://localhost:8501
```

Upload a supported PDF or image to begin analysis. 🎉

---

## 🔌 Optional Integrations

The core app works without any of these.

<details>
<summary><strong>🔤 Tesseract OCR (fallback OCR)</strong></summary>

Install separately and make sure the executable is on your system `PATH`.

Windows installer: <https://github.com/UB-Mannheim/tesseract/wiki>

</details>

<details>
<summary><strong>🐼 PaddleOCR (primary OCR)</strong></summary>

Install a PaddlePaddle build compatible with your OS and Python version first, then:

```powershell
pip install -r requirements-ocr.txt
```

</details>

<details>
<summary><strong>🦙 Ollama (local LLM extraction)</strong></summary>

1. Install Ollama from <https://ollama.com>
2. Pull the configured model:

```powershell
ollama pull qwen2.5:7b
```

3. Start the server:

```powershell
ollama serve
```

Model name and server URL are configurable in `config/settings.py`.

</details>

---

## ✅ Running Tests

```powershell
python -m pytest -q
```

| Metric | Result |
| ------ | -----: |
| Tests passed | **513** |
| Tests failed | 0 |
| Execution time | 41.26 s |
| Warnings | 296 |

**Coverage areas:** ingestion and extraction, OCR and classification, visual detection, verification engine, risk assessment, PDF metadata analysis, public dataset adapters and metrics, synthetic benchmark, Streamlit integration.

> Test results show **software test coverage**, not real-world verification accuracy.

---

## 🎯 Risk Assessment Methodology

Each finding contributes to the review-priority score according to its configured rule.

### Example Indicators

| Finding | Example Contribution |
| ------- | -------------------: |
| Required field missing | +10 |
| Critical field low confidence | +10 |
| **QR data mismatch** | **+25** |
| Required QR unreadable | +10 |
| **Cross-field date mismatch** | **+20** |
| Metadata review indicator | +5 |
| Required stamp not detected | +10 |
| Required signature not detected | +10 |

Rules and weights live in `config/risk_rules.py`.

### Risk Categories

| Category | Score Range |
| -------- | ----------: |
| 🟢 Low | 0 – 24 |
| 🟡 Moderate | 25 – 49 |
| 🟠 High | 50 – 74 |
| 🔴 Critical | 75 – 100 |

The score is capped at 100 and represents **review priority**, not fraud probability, authenticity, or a legal determination.

---

## ⚠️ Important Limitations

**OCR & Extraction**
- Quality depends on resolution and scan quality; poor scans can give inaccurate text.
- LLM extraction needs a locally running Ollama server.
- Extracted values may need human review.

**Visual Detection**
- Stamp and signature detection are image-processing heuristics.
- Presence detection does not authenticate a stamp or signature.
- QR decoding does not verify issuer identity or cryptographic authenticity.
- False positives and false negatives are possible.

**PDF Forensics**
- Metadata anomalies are review indicators, not proof of tampering.
- PDF metadata can be missing or modified.

**Risk Assessment**
- Scores are rule-based review-priority indicators.
- A score of zero does not establish authenticity.
- A high score does not prove fraud.
- Consequential decisions must involve human review.

**Dataset Evaluation**
- The 300-invoice dataset is synthetic.
- Real-world performance needs independent labelled datasets.
- Public dataset adapters do not imply every dataset was downloaded or evaluated.

---

## 👥 Team & Contributions

Built collaboratively by two developers using separate modules and Git branches to minimise integration conflicts.

| | Developer A — **Nishant** | Developer B — **Osama Shabih** |
| - | ------------------------- | ------------------------------ |
| **Focus** | 🧠 Document Intelligence | 🕵️ Verification & Risk Intelligence |
| **Branch** | `feature/document-intelligence` | `feature/verification-engine` |
| **Core work** | Ingestion, preprocessing, OCR, classification, extraction, local LLM | QR/barcode, stamp/signature, PDF forensics, consistency, risk engine, synthetic dataset |
| **Modules** | `modules/document_intelligence/` | `modules/verification/`, `modules/visual_detection.py`, `config/risk_rules.py`, `schemas/verification.py`, `data/` |

<details>
<summary><strong>🧠 Developer A — Nishant: detailed contributions</strong></summary>

1. **PDF & Image Ingestion** — loading, validation, PDF page rendering, SHA-256 preservation
2. **Image Preprocessing** — grayscale conversion, conservative denoising, OCR preparation
3. **OCR Integration** — PaddleOCR, Tesseract fallback, text blocks, bounding boxes, confidence
4. **Local LLM Integration** — Ollama-based optional extraction, local models, evidence validation
5. **Document Classification** — keyword-based, six categories, confidence and warnings
6. **Structured Field Extraction** — named fields, label/value extraction, invoice tables, evidence preservation

</details>

<details>
<summary><strong>🕵️ Developer B — Osama Shabih: detailed contributions</strong></summary>

1. **QR Detection & Decoding** — ZXing-C++ + OpenCV, payloads, coordinates, comparison with extracted fields
2. **Barcode Detection** — detection, decoding, values and geometry, identifier comparison
3. **Stamp Detection** — heuristic coloured-region and outline detection, structured results
4. **Signature Detection** — connected components, stroke characteristics, candidate regions
5. **PDF Forensics** — SHA-256, file size, dates, creator/producer, page count, encryption, review indicators
6. **Consistency Validation** — missing fields, date and amount checks, QR and barcode comparison, OCR confidence indicators
7. **Explainable Risk Assessment** — configurable rules, contribution tracking, duplicate prevention, four categories, explanations
8. **Synthetic Dataset** — 300 PDFs, controlled scenarios, ground truth, manifest, SHA-256 integrity

GitHub: <https://github.com/osamashabih6960>

</details>

### 🤝 Shared Integration Work

- Connecting document intelligence and verification components
- Establishing Pydantic data contracts
- Passing extracted fields into the verification engine
- Preserving the original document hash
- Combining findings into a unified report
- Streamlit dashboard integration and human review workflow
- End-to-end pipeline testing

---

## 🔄 Development Workflow

```mermaid
flowchart LR
    A["Project foundation"] --> B["Parallel development"]
    B --> C["document-intelligence branch"]
    B --> D["verification-engine branch"]
    C --> E["Independent testing"]
    D --> E
    E --> F["Integrate via shared schemas"]
    F --> G["Dashboard integration"]
    G --> H["Full test suite"]
    H --> I["Pull request review"]
    I --> J["Merge into main"]
```

---

## 🗺️ Roadmap

- [ ] Evaluate on larger, independently labelled real-world datasets
- [ ] Improved stamp and signature detection models
- [ ] More robust tampering analysis
- [ ] Advanced document classification
- [ ] Multilingual document support
- [ ] Detection precision / recall / F1 benchmarking
- [ ] Document-specific verification rules
- [ ] Enhanced human review and audit workflows
- [ ] Performance optimisation for large documents

---

## ⚖️ Licence & Ethical Use

DOXIS is intended for **academic, research, and development** purposes. Users must comply with the licences and usage restrictions of any public datasets they download or evaluate.

DOXIS must **not** be the sole basis for:

- ❌ Automatic rejection of applicants
- ❌ Financial or legal decisions
- ❌ Claims of document authenticity
- ❌ Claims of signature identity
- ❌ Consequential decisions without human review

The system is built to **assist** human reviewers, never replace them.

---

## 🔗 Links

- **Repository:** <https://github.com/nishnarudkar/Doxis---Intelligent-Document-Verification-Risk-Intelligence-Platform>
- **Osama Shabih:** <https://github.com/osamashabih6960>

---

<div align="center">

**DOXIS — Making Document Verification More Structured, Explainable, and Efficient.**

*Built with Python, Computer Vision, OCR, Local LLMs, and Explainable Risk Intelligence.*

⭐ If you find this project useful, consider giving it a star!

</div>