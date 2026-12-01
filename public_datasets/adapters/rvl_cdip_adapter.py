"""RVL-CDIP dataset adapter (optional).

RVL-CDIP — Ryerson Vision Lab Complex Document Information Processing
Source  : https://huggingface.co/datasets/aharley/rvl_cdip
          Original paper: https://arxiv.org/abs/1502.07058
Licence : RVL-CDIP is derived from IIT-CDIP which is for academic research only.
          See: https://ir.nist.gov/cdip/
Access  : Via Hugging Face datasets library or manual download.
          Full dataset is ~38 GB (400,000 document images).
          Use --max-samples to limit the download.

WARNING: Do not download the full dataset automatically.
Always use max_samples (default 500) when working with this adapter.

RVL-CDIP has 16 document classes:
0=letter, 1=form, 2=email, 3=handwritten, 4=advertisement, 5=scientific report,
6=scientific publication, 7=specification, 8=file folder, 9=news article,
10=budget, 11=invoice, 12=presentation, 13=questionnaire, 14=resume, 15=memo

Doxis mapping for classification evaluation:
- 1  (form)      → APPLICATION
- 11 (invoice)   → INVOICE
- others         → OTHER

No OCR ground truth is provided in RVL-CDIP; this adapter supports
classification evaluation only.

Dataset layout (HuggingFace cache or manual download)::

    rvl_cdip/
        images/
            <label_int>/
                <filename>.tif
        labels/
            train.txt    # <relative_path> <label_int>
            val.txt
            test.txt
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

from public_datasets.adapters.base_adapter import BaseAdapter, DatasetNotFoundError
from public_datasets.normalization.normalize_annotations import map_dataset_label_to_document_type
from public_datasets.normalization.schema import DatasetSplit, NormalizedSample

logger = logging.getLogger(__name__)

_DEFAULT_MAX_SAMPLES = 500   # Prevent accidentally loading 400k images

_RVL_CLASS_NAMES = {
    0: "letter", 1: "form", 2: "email", 3: "handwritten", 4: "advertisement",
    5: "scientific_report", 6: "scientific_publication", 7: "specification",
    8: "file_folder", 9: "news_article", 10: "budget", 11: "invoice",
    12: "presentation", 13: "questionnaire", 14: "resume", 15: "memo",
}

_SPLIT_FILES = {
    "train": "train.txt",
    "validation": "val.txt",
    "test": "test.txt",
}


class RVLCDIPAdapter(BaseAdapter):
    """Adapter for the RVL-CDIP document classification dataset."""

    DATASET_NAME = "rvl_cdip"

    def __init__(self, dataset_root: str | Path, max_samples: int | None = _DEFAULT_MAX_SAMPLES,
                 split: str | None = None, seed: int | None = None):
        # Enforce a default max_samples to prevent loading the full 400k dataset.
        if max_samples is None:
            logger.warning(
                "[rvl_cdip] max_samples not set. Defaulting to %d to prevent loading "
                "the full 400,000-image dataset. Pass max_samples explicitly to override.",
                _DEFAULT_MAX_SAMPLES,
            )
            max_samples = _DEFAULT_MAX_SAMPLES
        super().__init__(dataset_root, max_samples=max_samples, split=split, seed=seed)

    def _label_file(self) -> Path:
        """Locate the label text file for the requested split."""
        labels_dir = self.dataset_root / "labels"
        if not labels_dir.exists():
            raise DatasetNotFoundError(
                f"[rvl_cdip] labels/ directory not found under {self.dataset_root}. "
                "Run: python scripts/download_public_datasets.py --datasets rvl_cdip"
            )
        wanted = self.split or "test"
        label_file = labels_dir / _SPLIT_FILES[wanted]
        if not label_file.exists() and self.split:
            raise DatasetNotFoundError(f"[rvl_cdip] Split {self.split!r} not found: {label_file}")
        if not label_file.exists():
            # Fallback: take whichever file exists
            existing = [labels_dir / f for f in _SPLIT_FILES.values() if (labels_dir / f).exists()]
            if not existing:
                raise DatasetNotFoundError(f"[rvl_cdip] No label files found in {labels_dir}.")
            label_file = existing[0]
            logger.warning("[rvl_cdip] Requested split '%s' not found; using %s.", wanted, label_file.name)
        return label_file

    def _iter_raw(self) -> Iterator[NormalizedSample]:
        label_file = self._label_file()
        images_base = self.dataset_root / "images"

        split_name = label_file.stem   # "train", "val", "test"
        split_enum = {
            "train": DatasetSplit.TRAIN,
            "val": DatasetSplit.VALIDATION,
            "test": DatasetSplit.TEST,
        }.get(split_name, DatasetSplit.UNKNOWN)

        try:
            lines = label_file.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise DatasetNotFoundError(f"[rvl_cdip] Cannot read {label_file}: {exc}") from exc

        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(maxsplit=1)
            if len(parts) != 2:
                continue
            rel_path, label_str = parts
            try:
                label_int = int(label_str)
            except ValueError:
                continue

            class_name = _RVL_CLASS_NAMES.get(label_int)
            if class_name is None:
                self._skip("unknown_class_id", label_file, label_int)
                continue
            # Label paths are relative to images/; some mirrors include the prefix.
            found = [p for p in (images_base / rel_path, self.dataset_root / rel_path) if p.is_file()]
            rel_img = found[0].relative_to(self.dataset_root).as_posix() if found else None
            doxis_type = map_dataset_label_to_document_type(class_name)

            yield NormalizedSample(
                sample_id=f"rvl_cdip_{split_name}_{Path(rel_path).with_suffix('').as_posix().replace('/', '_')}",
                dataset_name=self.DATASET_NAME,
                source_image_path=rel_img,
                document_type=doxis_type.value if doxis_type else "other",
                split=split_enum,
                ocr_ground_truth=None,       # RVL-CDIP has no OCR ground truth
                text_blocks=[],
                bounding_boxes=[],
                normalized_fields={},         # No field-level ground truth
                raw_annotations={"path": rel_path, "label_int": label_int, "label_str": class_name},
                classification_label=class_name,
                metadata={
                    "rvl_class_id": label_int,
                    "note": "RVL-CDIP provides classification labels only; no OCR ground truth.",
                },
            )
