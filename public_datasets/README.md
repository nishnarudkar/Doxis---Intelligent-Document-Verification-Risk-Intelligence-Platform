# Doxis Public Dataset Integration

This package adds an optional, self-contained evaluation pipeline to Doxis. It measures OCR, field extraction, document classification, and bounding-box quality against six published research datasets without modifying any existing Doxis module.

**No dataset is downloaded automatically.** Every download is an explicit opt-in command. No dataset content is committed to the repository.

---

## Table of Contents

1. [Supported Datasets](#supported-datasets)
2. [What Each Dataset Measures](#what-each-dataset-measures)
3. [Licence Summary](#licence-summary)
4. [Architecture](#architecture)
5. [Installation](#installation)
6. [Workflow Overview](#workflow-overview)
7. [Downloading Datasets](#downloading-datasets)
8. [Preparing Datasets](#preparing-datasets)
9. [Running Evaluation](#running-evaluation)
10. [Output Files](#output-files)
11. [Evaluation Metrics Reference](#evaluation-metrics-reference)
12. [Extending the Pipeline](#extending-the-pipeline)
13. [Important Limitations and Caveats](#important-limitations-and-caveats)
14. [Dataset Citations](#dataset-citations)

---

## Supported Datasets

| Dataset | Document category | Licence | Download method | Ground truth |
|---------|------------------|---------|-----------------|--------------|
| **FUNSD** | Application form | Non-commercial research | Free URL download | OCR text, key-value pairs, bounding boxes |
| **SROIE** | Receipt (invoice-like) | CC BY 4.0 tag + ICDAR terms | HuggingFace | OCR text, 4 structured fields, bounding boxes |
| **CORD** | Receipt (invoice-like) | CC BY 4.0 | HuggingFace | OCR text, total/subtotal/tax/tip fields, word boxes |
| **MIDV-500** | Identity document | See paper | Manual download | Field values under positional names, document quad |
| **EPHOIE** *(optional)* | Exam paper header | Academic only | Manual download | OCR text, 8 header fields |
| **RVL-CDIP** *(optional)* | Mixed (16 classes) | Academic only | HuggingFace | Classification label only |

---

## What Each Dataset Measures

### FUNSD — Form Understanding in Noisy Scanned Documents

FUNSD contains 199 real scanned forms with entity-level labels (`question`, `answer`, `header`, `other`) and linking annotations that connect question entities to their answer entities. It is the primary benchmark for the **application form** pipeline in Doxis.

Supported metrics: OCR CER/WER · Key-value extraction F1 · Bounding-box IoU

### SROIE — ICDAR 2019 Receipt OCR and Information Extraction

SROIE provides OCR ground truth at line level (box plus text) and four structured fields: company name, date, address, and total amount. It exercises the invoice-type pipeline but represents a specific sub-type (retail receipts).

**SROIE is not a general invoice dataset.** Performance on SROIE does not reflect extraction quality for purchase orders, pro-forma invoices, or other invoice formats.

Supported metrics: OCR CER/WER · Exact Match and F1 for company, date, address, total · Bounding-box IoU

### CORD — Consolidated Receipt Dataset

CORD releases 1,000 annotated receipt images (11,000 were collected) with hierarchical semantic categories (menu items, totals, tax, tip, store information). It is richer than SROIE but covers the same receipt domain.

Supported metrics: OCR CER/WER · Semantic field F1 · Bounding-box IoU

### MIDV-500 — Mobile Identity Document Video Dataset

MIDV-500 covers 50 identity document types (national IDs, passports, driving licences) across 500 video clips. This adapter uses still frames. Ground truth provides field-level annotations (name, surname, birth date, document number, etc.) but no standalone OCR transcript.

**MIDV-500 uses academic template documents. Never substitute real personal identity documents.**

Supported metrics: OCR value recall (are the annotated values in the OCR text?). Native field names are positional (`field01`...), so extraction F1 is unsupported; so is perspective correction.

### EPHOIE — Exam Paper Head OCR and Information Extraction *(optional)*

EPHOIE contains Chinese academic examination paper header regions labelled with eight fields: student name, student ID, school, subject, date, score, class, and teacher.

**EPHOIE documents are exam paper headers, not academic marksheets.** An exam header records administrative metadata about a sitting; a marksheet records a student's grades across subjects. They are structurally different documents. Use this dataset only as a supplementary OCR benchmark.

Supported metrics: OCR CER · Header field extraction F1. WER is unsupported (Chinese text has no word spaces). The upstream label format is unverified; see the adapter docstring

### RVL-CDIP — Document Image Classification *(optional)*

RVL-CDIP is a 400,000-image classification dataset spanning 16 document categories (letter, form, email, invoice, etc.). It carries classification labels only — there is no OCR ground truth and no field-level annotation.

**The full dataset is approximately 38 GB. Always set `--max-samples` when using this dataset.** The adapter enforces a default cap of 500 samples.

Supported metrics: Classification accuracy, macro F1, confusion matrix

---

## Licence Summary

| Dataset | Licence | Key restriction |
|---------|---------|----------------|
| FUNSD | Custom | Non-commercial, research and educational use only; not CC BY |
| CORD | CC BY 4.0 | Attribute the authors |
| SROIE | Hugging Face copy tagged CC BY 4.0 | The ICDAR 2019 competition terms also apply |
| MIDV-500 | Source images public domain / public copyright licences | Read the paper; cite it |
| EPHOIE | Non-commercial research | Signed application form required; encrypted archive |
| RVL-CDIP | "other" (IIT-CDIP origin) | Check the source terms before use |

Always read the licence for the dataset you are using before publishing results. Downloaded dataset files must not be committed to this repository.

---

## Architecture

```
public_datasets/
│
├── __init__.py
├── README.md
│
├── adapters/
│   ├── base_adapter.py              # Abstract BaseAdapter, DatasetNotFoundError, AdapterError
│   ├── funsd_adapter.py             # FUNSDAdapter
│   ├── sroie_adapter.py             # SROIEAdapter
│   ├── cord_adapter.py              # CORDAdapter
│   ├── midv500_adapter.py           # MIDV500Adapter
│   ├── registry.py                  # Adapter registry used by all scripts
│   ├── ephoie_adapter.py            # EPHOIEAdapter
│   └── rvl_cdip_adapter.py          # RVLCDIPAdapter
│
├── normalization/
│   ├── schema.py                    # NormalizedSample (Pydantic), TextBlock, NormalizedBoundingBox
│   └── normalize_annotations.py     # Text, date, amount, label normalizers
│
├── evaluation/
│   ├── ocr_metrics.py               # CER, WER, OCRMetricsSummary
│   ├── extraction_metrics.py        # Exact Match, NEM, token F1, ExtractionMetricsSummary
│   ├── classification_metrics.py    # Accuracy, F1, confusion matrix
│   ├── bbox_metrics.py              # IoU, detection P/R/F1, BBoxMetricsSummary
│   ├── evaluation_runner.py         # evaluate_dataset(): per dataset and document type
│   ├── predictors.py                # none / echo / noisy / oracle-text / doxis
│   ├── synthetic_benchmark.py       # Synthetic benchmark evaluation
│   └── report_generator.py          # to_json(), to_csv(), to_markdown(), write_reports()
│
└── config/
    ├── __init__.py                  # DatasetConfig dataclass, load_dataset_configs()
    └── datasets.yaml               # Dataset registry (name, licence, URLs, sample caps)
```

### Data flow

```
datasets.yaml
     │
     ▼
DatasetConfig (config/__init__.py)
     │
     ▼
Adapter.load_samples()
     │  raw dataset files → NormalizedSample objects
     ▼
evaluate_dataset(samples, predict_fn)
     │  NormalizedSample → prediction dict → metric accumulators
     ▼
write_reports(result, output_dir)
     │
     ├── eval_<dataset>_<timestamp>.json
     ├── eval_<dataset>_<timestamp>.csv
     └── eval_<dataset>_<timestamp>.md
```

### NormalizedSample — the universal sample contract

Every adapter produces `NormalizedSample` objects. Fields that a dataset does not provide remain `None`; they are never fabricated.

```python
NormalizedSample(
    sample_id="funsd_train_0001",
    dataset_name="funsd",
    source_image_path="dataset/training_data/images/0001.png",
    document_type="application",
    split=DatasetSplit.TRAIN,

    # OCR ground truth (None when dataset does not provide it)
    ocr_ground_truth="Full Name John Doe Date 01/01/2024",
    text_blocks=[TextBlock(text="Full Name", bbox=NormalizedBoundingBox(...), label="question")],
    bounding_boxes=[NormalizedBoundingBox(x1=10, y1=20, x2=100, y2=40)],

    # Structured field ground truth (empty dict when not available)
    normalized_fields={"Full Name": "John Doe"},

    # Raw source annotations preserved verbatim
    raw_annotations={"form": [...]},

    # Classification label (original dataset string)
    classification_label="form",

    metadata={"annotation_path": "..."},
)
```

### BaseAdapter contract

All adapters extend `BaseAdapter`:
- Adapters **must not download data themselves**. That is the downloader script's job.
- Adapters operate on already-downloaded data at a configurable `dataset_root`.
- `load_samples()` respects `max_samples` and returns a plain `list[NormalizedSample]`.
- `DatasetNotFoundError` is raised when the expected directory structure is missing, with a message telling the user which download command to run.

---

## Installation

The `public_datasets` package has no additional runtime dependencies beyond the core Doxis requirements. The optional dependencies below are only needed for specific scripts.

```powershell
# Activate the project venv
.venv\Scripts\Activate.ps1

# Core requirements (include PyYAML)
pip install -r requirements.txt

# Required to download SROIE, CORD, and RVL-CDIP via HuggingFace
pip install -r requirements-eval.txt
```

MIDV-500 and EPHOIE require manual download; no additional Python dependency is needed beyond the standard library.

---

## Workflow Overview

```
1. Download  →  2. Prepare  →  3. Evaluate  →  4. Review reports
```

Each step is a separate script. Downloads resume when the command is repeated, pin the dataset revision and record provenance. Steps 1 and 2 only need to run once per dataset. Step 3 can be run repeatedly with different configurations.

---

## Downloading Datasets

```powershell
# List all available datasets with access type and sample caps
python scripts/download_public_datasets.py --list

# Download FUNSD (199 forms; non-commercial research use)
python scripts/download_public_datasets.py --datasets funsd

# Download SROIE via HuggingFace
python scripts/download_public_datasets.py --datasets sroie

# Download CORD with a sample cap (full dataset is ~1.8 GB)
python scripts/download_public_datasets.py --datasets cord --max-samples 100

# Download RVL-CDIP with a strict cap — NEVER omit --max-samples for this dataset
python scripts/download_public_datasets.py --datasets rvl_cdip --max-samples 200

# Download multiple datasets in one command
python scripts/download_public_datasets.py --datasets funsd sroie cord

# Dry run: print what would happen without downloading anything
python scripts/download_public_datasets.py --datasets funsd --dry-run
```

**MIDV-500 and EPHOIE require manual download.** Running the script for these datasets prints the access instructions and exits:

```
[midv500] MANUAL DOWNLOAD REQUIRED
Download from ftp://smartengines.com/midv-500/ and extract to
datasets/midv500/<NN_doc>/. Cite the paper in any publication.
```

Downloaded files are stored in `datasets/<dataset_name>/` which is excluded from git tracking. A download registry at `datasets/.download_registry.json` records the source URL, licence, download timestamp, and sample cap used.

---

## Preparing Datasets

The preparation step validates the downloaded structure and builds a sample index used for fast loading during evaluation.

```powershell
# Prepare all datasets that have been downloaded
python scripts/prepare_public_datasets.py

# Prepare a specific dataset
python scripts/prepare_public_datasets.py --datasets funsd

# Limit indexed samples (useful during development)
python scripts/prepare_public_datasets.py --datasets funsd --max-samples 50

# Write index to a custom location
python scripts/prepare_public_datasets.py --output-dir my_index/
```

Index files are written to `datasets/.index/<dataset_name>.json` and contain sample counts, split distribution, and coverage statistics for each ground-truth type.

Example index output:
```json
{
  "name": "funsd",
  "status": "ok",
  "sample_count": 149,
  "splits": ["train", "test"],
  "has_ocr_gt": 149,
  "has_field_gt": 149,
  "has_classification_gt": 149,
  "has_bbox_gt": 149
}
```

---

## Running Evaluation

### Predictors

`--predictor` selects where predictions come from. An output that a predictor does not produce is reported as *unsupported*, never as an error.

| Predictor | Needs | Measures |
|-----------|-------|----------|
| `none` (default) | nothing | Loading, coverage and reporting only |
| `echo` | nothing | Self-test: every available metric must be perfect |
| `noisy` | nothing | Self-test with seeded corruption |
| `oracle-text` | nothing (`--use-llm`: Ollama) | Real classifier/extractor on ground-truth text, without OCR errors |
| `doxis` | PaddleOCR or Tesseract (`--use-llm`: Ollama) | The real Doxis OCR, classification and extraction |

```powershell
python scripts/evaluate_public_datasets.py --datasets funsd --predictor echo
python scripts/evaluate_public_datasets.py --datasets funsd --predictor oracle-text
python scripts/evaluate_public_datasets.py --datasets funsd --predictor doxis --max-samples 20
python scripts/evaluate_public_datasets.py --datasets sroie --predictor doxis --use-llm
```

`--use-doxis-pipeline` still works and means `--predictor doxis`. If no OCR engine (or, with `--use-llm`, no Ollama) is available the command stops with exit code 1 instead of scoring empty output.

### Synthetic benchmark (separate from public datasets)

```powershell
python scripts/evaluate_synthetic_benchmark.py --root path/to/doxis_benchmark_v1
python scripts/evaluate_synthetic_benchmark.py --root path/to/doxis_benchmark_v1 --text-source ocr --use-llm
```

It scores missing required fields, QR payload mismatches, date and arithmetic inconsistencies, missing visual elements and expired identity documents, plus QR/stamp/signature presence. Reports go to `reports/synthetic/`. The benchmark is only read, and every PDF is checked against its recorded SHA-256. Each document runs through `analyze_document` exactly like an upload; nothing from the ground truth reaches the pipeline except the visual elements a document type is expected to carry.

Known fixture issue: INV-002 is labelled as an arithmetic anomaly, but 5,000 + 5,000 + 1,800 tax equals the printed total of 11,800, so a correct check reports a miss against that label.

### Additional options

```powershell
# Set IoU threshold for bounding-box detection metrics (default: 0.5)
python scripts/evaluate_public_datasets.py --datasets funsd --iou-threshold 0.75

# Set a reproducibility seed recorded in the report (default: 42)
python scripts/evaluate_public_datasets.py --datasets funsd --seed 123

# Cap evaluated samples
python scripts/evaluate_public_datasets.py --datasets cord --max-samples 50

# Write reports to a custom directory
python scripts/evaluate_public_datasets.py --datasets funsd --output-dir reports/eval/

# Evaluate all downloaded datasets in one run
python scripts/evaluate_public_datasets.py
```

---

## Output Files

All reports are written to `reports/public_datasets/<dataset_name>/` by default.

| File | Format | Description |
|------|--------|-------------|
| `eval_<dataset>_<timestamp>.json` | JSON | Full structured report with all metric values, config, and timestamp |
| `eval_<dataset>_<timestamp>.csv` | CSV | Flat metric summary suitable for spreadsheet comparison |
| `eval_<dataset>_<timestamp>.md` | Markdown | Human-readable report with tables for each metric category |
| `datasets/.index/<dataset>.json` | JSON | Sample index built during preparation |
| `datasets/.download_registry.json` | JSON | Download provenance log |

### Sample report

Actual result of `--datasets funsd --predictor oracle-text` (199 forms, keyword classifier, no LLM):

```markdown
| Total samples | 199 |
| Evaluated | 199 |
| Skipped | 0 |

| scope_generic_form_rate | 0.5930 | 118 of 199 generic forms |
| scope_unknown_rate | 0.4020 | 80 of 199 generic forms |
| scope_supported_rate | 0.0050 | 1 of 199 generic forms |

Unsupported: classification (documents are outside the supported document types), ocr_cer, ocr_wer, bbox, field_extraction
```

FUNSD holds general business forms, so it is reported by scope and not scored against the six Doxis types. Two runs with the same inputs have the same `content_sha256`.

---

## Evaluation Metrics Reference

### OCR metrics (`evaluation/ocr_metrics.py`)

**Character Error Rate (CER)**

```
CER = edit_distance(reference_chars, hypothesis_chars) / len(reference_chars)
```

Lower is better. CER > 1.0 is possible when the hypothesis is much longer than the reference (over-generation). Both strings are whitespace-normalised before comparison.

**Word Error Rate (WER)**

```
WER = edit_distance(reference_words, hypothesis_words) / len(reference_words)
```

Lower is better. Computed over whitespace-tokenized word sequences.

Both metrics return `None` when the reference is empty or absent, and those samples are reported as skipped rather than penalised.

---

### Field extraction metrics (`evaluation/extraction_metrics.py`)

**Exact Match (EM)**
Whitespace-normalised string equality. Case-sensitive.

**Normalised Exact Match (NEM)**
Equality after date/amount/punctuation normalisation. Separators inside numbers are significant.

**Field-level Precision / Recall / F1**
TP = NEM match, FP = wrong value, FN = wrong or missing value. Missing and wrong are counted separately.

**Token-level F1**
Bag-of-words overlap following the SQuAD evaluation methodology.

```
precision = |common tokens| / |predicted tokens|
recall    = |common tokens| / |reference tokens|
F1        = 2 * precision * recall / (precision + recall)
```

**Key safeguard:** Fields absent from the ground truth are silently skipped — they are not counted as extraction failures. Fields present in the ground truth but absent from predictions count as misses (recall penalty). This prevents inflating scores by not predicting rare fields.

---

### Classification metrics (`evaluation/classification_metrics.py`)

Standard multi-class metrics computed from a running confusion matrix:

- **Accuracy** = correct predictions / total evaluated samples
- **Per-class Precision** = TP / (TP + FP)
- **Per-class Recall** = TP / (TP + FN)
- **Per-class F1** = harmonic mean of precision and recall
- **Macro averages** = unweighted mean across all classes

Samples without a classification ground-truth label are counted as skipped, not as errors.

---

### Bounding-box metrics (`evaluation/bbox_metrics.py`)

**IoU (Intersection over Union)**

```
IoU = area(A ∩ B) / area(A ∪ B)
```

**Detection metrics** (greedy matching at a configurable IoU threshold, default 0.5):

- Pairs are matched one-to-one in order of decreasing IoU.
- Line-level and word-level boxes are never compared; that case is reported as unsupported.
- Unmatched ground-truth boxes are false negatives.
- Unmatched predicted boxes are false positives.
- Precision, Recall, F1 are derived from TP/FP/FN counts.

Samples with no ground-truth boxes are counted as skipped (not scored).

---

## Extending the Pipeline

### Adding a new dataset adapter

1. Create `public_datasets/adapters/<name>_adapter.py` extending `BaseAdapter`.
2. Set `DATASET_NAME = "<name>"`.
3. Implement `_iter_raw()` to yield `NormalizedSample` objects.
4. Keep `raw_annotations` populated with the original source data.
5. Add the dataset entry to `public_datasets/config/datasets.yaml`.
6. Add the class to `ADAPTERS` in `adapters/registry.py` (and an `HF_WRITERS` entry in `download.py` for Hugging Face data).
7. Write adapter tests in `tests/test_dataset_adapters.py` using a temporary-directory fixture.

### Adding a new metric

1. Add the metric function to the appropriate file in `evaluation/`.
2. Update the corresponding `*Summary` dataclass's `add()` and `to_dict()` methods.
3. Update `evaluation_runner.py` to call the new metric.
4. Update `report_generator.py` to include the new metric in all three output formats.
5. Write tests in `tests/test_evaluation.py`.

---

## Important Limitations and Caveats

**SROIE is not a general invoice benchmark.**
SROIE contains point-of-sale receipts with a fixed four-field structure. Invoice documents in production vary widely in layout, language, and field names. Do not use SROIE performance numbers to characterise general invoice extraction quality.

**EPHOIE measures exam paper header extraction, not marksheet verification.**
Exam paper headers contain administrative fields (student ID, subject, date). Academic marksheets contain subject-wise grades, aggregate scores, and institutional details. These are different documents; a model that extracts EPHOIE headers well does not necessarily perform well on marksheets.

**MIDV-500 uses synthesised academic template documents.**
Do not substitute real personal identity documents in any experiment, demo, or evaluation run. The platform does not verify document authenticity, and running real identity documents through any OCR or ML pipeline raises serious data-protection concerns.

**RVL-CDIP is a classification-only benchmark.**
It provides no OCR ground truth and no field-level annotations. Any OCR or extraction metric for RVL-CDIP will show "not evaluated" in the reports, which is correct behaviour.

**Mock predictors are a pipeline health check, not a measurement.**
Reports from `none`, `echo` and `noisy` say so at the top. OCR quality can only be measured with `--predictor doxis`.

**Public datasets carry no fraud labels.**
Do not attempt to infer fraud labels from these datasets. Doxis risk scores remain review-priority heuristics; they are not grounded in any publicly labelled fraud dataset.

---

## Dataset Citations

If you publish results using these datasets, cite the original papers:

**FUNSD**
> Guillaume Jaume, Hazim Kemal Ekenel, Jean-Philippe Thiran. "FUNSD: A Dataset for Form Understanding in Noisy Scanned Documents." *ICDAR Workshop on Robust Reading*, 2019.

**SROIE**
> Huang, Zheng, Kai Chen, Jianhua He, et al. "ICDAR2019 Competition on Scanned Receipt OCR and Information Extraction." *ICDAR*, 2019.

**CORD**
> Seunghyun Park, Seung Shin, Bado Lee, et al. "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing." *Workshop on Document Intelligence at NeurIPS*, 2019.

**MIDV-500**
> Konstantin Bulatov, Daniil Almukhin, Daniil Nikolaev, et al. "MIDV-500: A Dataset for Identity Documents Analysis and Recognition on Mobile Devices in Video Stream." *ICMV*, 2018.

**EPHOIE**
> Jianfeng Wang, Zhengyuan Yang, Xiaowei Hu, et al. "Towards Robust Visual Information Extraction in Real World: New Dataset and Novel Solution." *AAAI*, 2021.

**RVL-CDIP**
> Adam W. Harley, Alex Ufkes, Konstantinos G. Derpanis. "Evaluation of Deep Convolutional Nets for Document Image Classification and Retrieval." *ICDAR*, 2015.
