# Doxis Public Dataset Integration

This package adds optional public-dataset evaluation to the Doxis platform.
No dataset is downloaded automatically — every download is an explicit opt-in.

## Supported datasets

| Dataset | Document type | Licence | Download method | GT types |
|---------|--------------|---------|-----------------|----------|
| FUNSD | Application form | CC BY 4.0 | Free URL | OCR, field KV, bboxes |
| SROIE | Receipt (invoice-like) | Academic only | HuggingFace | OCR, 4 fields, bboxes |
| CORD | Receipt (invoice-like) | CC BY 4.0 | HuggingFace | OCR, semantic fields, bboxes |
| MIDV-500 | Identity document | Academic non-commercial | Manual | Field extraction |
| EPHOIE *(optional)* | Exam header ≠ marksheet | Academic only | Manual | OCR, header fields |
| RVL-CDIP *(optional)* | Mixed (16 classes) | Academic only | HuggingFace | Classification only |

## Important limitations

- **SROIE** receipts are not general invoices. Performance on SROIE does not reflect invoice extraction quality for other document types.
- **EPHOIE** contains Chinese exam paper *headers*, not academic marksheets. The two are different documents.
- **MIDV-500** uses academic template documents. Never use real personal identity documents.
- **RVL-CDIP** provides classification labels only — no OCR ground truth, no field annotations.
- Risk scores in Doxis are review-priority heuristics, not fraud probabilities. Public datasets carry no fraud labels.

---

## Installation

```powershell
# Activate the project venv first
.venv\Scripts\Activate.ps1

# Required for YAML config loading
pip install pyyaml

# Required for HuggingFace dataset downloads (SROIE, CORD, RVL-CDIP)
pip install datasets
```

---

## Download commands

```powershell
# List all available datasets
python scripts/download_public_datasets.py --list

# Download FUNSD (small, free, 199 forms)
python scripts/download_public_datasets.py --datasets funsd

# Download SROIE via HuggingFace
python scripts/download_public_datasets.py --datasets sroie

# Download CORD (100 samples by default)
python scripts/download_public_datasets.py --datasets cord --max-samples 100

# Download RVL-CDIP with strict sample cap (full dataset is 38 GB)
python scripts/download_public_datasets.py --datasets rvl_cdip --max-samples 200

# Dry run to see what would happen
python scripts/download_public_datasets.py --datasets funsd --dry-run
```

MIDV-500 and EPHOIE require manual download. The download script will print instructions.

---

## Preparation commands

After downloading, build the sample index:

```powershell
# Prepare all downloaded datasets
python scripts/prepare_public_datasets.py

# Prepare a specific dataset
python scripts/prepare_public_datasets.py --datasets funsd

# Limit to 50 samples during development
python scripts/prepare_public_datasets.py --datasets funsd --max-samples 50
```

Index files are written to `datasets/.index/<dataset_name>.json`.

---

## Evaluation commands

```powershell
# Evaluate with mock predictions (no ML models needed — tests the pipeline)
python scripts/evaluate_public_datasets.py --datasets funsd

# Evaluate with Doxis OCR pipeline (PaddleOCR/Tesseract, no LLM)
python scripts/evaluate_public_datasets.py --datasets sroie --use-doxis-pipeline

# Evaluate with OCR + LLM extraction (requires local Ollama)
python scripts/evaluate_public_datasets.py --datasets funsd --use-doxis-pipeline --use-llm

# Custom IoU threshold and reproducibility seed
python scripts/evaluate_public_datasets.py --datasets cord --iou-threshold 0.75 --seed 42

# Custom output directory
python scripts/evaluate_public_datasets.py --datasets funsd --output-dir reports/eval/
```

---

## Output locations

| File | Description |
|------|-------------|
| `reports/public_datasets/<dataset>/eval_<dataset>_<timestamp>.json` | Full structured report |
| `reports/public_datasets/<dataset>/eval_<dataset>_<timestamp>.csv` | Flat metrics summary |
| `reports/public_datasets/<dataset>/eval_<dataset>_<timestamp>.md` | Human-readable Markdown |
| `datasets/.index/<dataset>.json` | Sample index built during preparation |
| `datasets/.download_registry.json` | Download provenance log |

---

## Architecture

```
public_datasets/
    __init__.py
    README.md
    adapters/
        base_adapter.py          # Abstract base + DatasetNotFoundError
        funsd_adapter.py
        sroie_adapter.py
        cord_adapter.py
        midv500_adapter.py
        ephoie_adapter.py
        rvl_cdip_adapter.py
    normalization/
        schema.py                # NormalizedSample Pydantic model
        normalize_annotations.py # Text, date, amount, label normalisation
    evaluation/
        ocr_metrics.py           # CER, WER
        extraction_metrics.py    # EM, NEM, token-level F1
        classification_metrics.py # Accuracy, F1, confusion matrix
        bbox_metrics.py          # IoU, detection P/R/F1
        evaluation_runner.py     # Connects samples to metrics
        report_generator.py      # JSON / CSV / Markdown output
    config/
        __init__.py              # DatasetConfig loader
        datasets.yaml            # Dataset registry with licences

scripts/
    download_public_datasets.py
    prepare_public_datasets.py
    evaluate_public_datasets.py
```

---

## Dataset source citations

- **FUNSD**: Guillaume Jaume et al. "FUNSD: A Dataset for Form Understanding in Noisy Scanned Documents." ICDAR 2019.
- **SROIE**: Huang et al. "ICDAR2019 Competition on Scanned Receipt OCR and Information Extraction." ICDAR 2019.
- **CORD**: Park et al. "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing." NeurIPS 2019.
- **MIDV-500**: Bulatov et al. "MIDV-500: A Dataset for Identity Documents Analysis and Recognition on Mobile Devices in Video Stream." ICMV 2018.
- **EPHOIE**: Wang et al. "Towards Robust Visual Information Extraction in Real World: New Dataset and Novel Solution." AAAI 2021.
- **RVL-CDIP**: Harley et al. "Evaluation of Deep Convolutional Nets for Document Image Classification and Retrieval." ICDAR 2015.
