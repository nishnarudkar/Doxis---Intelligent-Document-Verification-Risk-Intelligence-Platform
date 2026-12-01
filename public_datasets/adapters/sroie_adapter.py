"""SROIE (ICDAR 2019) dataset adapter.

SROIE — Scanned Receipts OCR and Information Extraction
Source  : https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE
          (original competition: https://rrc.cvc.uab.es/?ch=13)
Licence : Academic research use only (ICDAR competition terms).
          Do not redistribute raw dataset files.
Access  : Via Hugging Face datasets library or manual download from competition page.

This adapter treats SROIE as an invoice-like receipt benchmark.
It is NOT a general invoice dataset — receipts are a specific sub-type.
Do not infer document fraud labels from this dataset.

Dataset layout (HuggingFace download layout)::

    sroie/
        train/
            <sample_id>.jpg
            <sample_id>.txt           # OCR ground truth (line per word with bbox)
            <sample_id>_key.json      # Structured fields
        test/
            <sample_id>.jpg
            <sample_id>.txt

Key JSON fields: company, date, address, total

The .txt format is::
    x1,y1,x2,y2,x3,y3,x4,y4,text
(four-point polygon + text)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator

from public_datasets.adapters.base_adapter import BaseAdapter, DatasetNotFoundError
from public_datasets.normalization.normalize_annotations import (
    normalize_amount,
    normalize_date,
    normalize_text,
)
from public_datasets.normalization.schema import (
    DatasetSplit,
    NormalizedBoundingBox,
    NormalizedSample,
    TextBlock,
)

logger = logging.getLogger(__name__)

_SROIE_FIELDS = ("company", "date", "address", "total")


class SROIEAdapter(BaseAdapter):
    """Adapter for the SROIE receipt OCR and extraction dataset."""

    DATASET_NAME = "sroie"

    def _split_path(self, name: str) -> Path | None:
        p = self.dataset_root / name
        return p if p.exists() else None

    def _splits(self) -> list[tuple[str, DatasetSplit, Path]]:
        mapping = {
            "train": DatasetSplit.TRAIN,
            "test": DatasetSplit.TEST,
        }
        wanted = {self.split} if self.split in mapping else set(mapping.keys())
        result = []
        for name, enum in mapping.items():
            if name not in wanted:
                continue
            p = self._split_path(name)
            if p:
                result.append((name, enum, p))
        if not result:
            raise DatasetNotFoundError(
                f"[sroie] No split directories found under {self.dataset_root}. "
                "Run: python scripts/download_public_datasets.py --datasets sroie"
            )
        return result

    @staticmethod
    def _parse_txt(txt_path: Path) -> list[TextBlock]:
        """Parse SROIE OCR ground-truth file (four-point polygon + text)."""
        blocks: list[TextBlock] = []
        try:
            lines = txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return blocks
        for line in lines:
            line = line.strip()
            if not line:
                continue
            # Format: x1,y1,x2,y2,x3,y3,x4,y4,text  (9+ comma-separated tokens)
            parts = line.split(",", 8)
            if len(parts) < 9:
                continue
            try:
                coords = [float(parts[i]) for i in range(8)]
                text = parts[8].strip()
            except ValueError:
                continue
            # Convert 4-point polygon to axis-aligned bbox
            xs = coords[0::2]
            ys = coords[1::2]
            bbox = NormalizedBoundingBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys))
            if text:
                blocks.append(TextBlock(text=text, bbox=bbox))
        return blocks

    @staticmethod
    def _parse_key(key_path: Path) -> dict[str, str | None]:
        """Parse SROIE structured field annotations."""
        try:
            with key_path.open(encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError):
            return {k: None for k in _SROIE_FIELDS}
        return {k: data.get(k) for k in _SROIE_FIELDS}

    def _iter_raw(self) -> Iterator[NormalizedSample]:
        for split_name, split_enum, split_dir in self._splits():
            # Collect unique sample stems from jpg files
            image_paths = {p.stem: p for p in sorted(split_dir.glob("*.jpg"))}

            for stem, img_path in image_paths.items():
                txt_path = split_dir / f"{stem}.txt"
                key_path = split_dir / f"{stem}_key.json"

                text_blocks = self._parse_txt(txt_path) if txt_path.exists() else []
                raw_fields = self._parse_key(key_path) if key_path.exists() else {k: None for k in _SROIE_FIELDS}

                # Normalize structured fields
                normalized_fields: dict[str, str | None] = {}
                if raw_fields.get("company"):
                    normalized_fields["company"] = normalize_text(raw_fields["company"])
                if raw_fields.get("date"):
                    normalized_fields["date"] = normalize_date(raw_fields["date"])
                if raw_fields.get("address"):
                    normalized_fields["address"] = normalize_text(raw_fields["address"])
                if raw_fields.get("total"):
                    normalized_fields["total_amount"] = normalize_amount(raw_fields["total"])

                ocr_gt = " ".join(b.text for b in text_blocks) if text_blocks else None
                bboxes = [b.bbox for b in text_blocks if b.bbox is not None]

                yield NormalizedSample(
                    sample_id=f"sroie_{split_name}_{stem}",
                    dataset_name=self.DATASET_NAME,
                    source_image_path=str(img_path.relative_to(self.dataset_root)),
                    document_type="invoice",   # receipt treated as invoice-like
                    split=split_enum,
                    ocr_ground_truth=ocr_gt,
                    text_blocks=text_blocks,
                    bounding_boxes=bboxes,
                    normalized_fields=normalized_fields,
                    raw_annotations={"fields": raw_fields},
                    classification_label="receipt",
                    metadata={"note": "SROIE receipts are not general invoices."},
                )
