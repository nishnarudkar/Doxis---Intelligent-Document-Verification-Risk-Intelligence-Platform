"""SROIE (ICDAR 2019) dataset adapter.

SROIE — Scanned Receipts OCR and Information Extraction
Source  : https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE
          (original competition: https://rrc.cvc.uab.es/?ch=13)
Licence : The Hugging Face copy is tagged CC BY 4.0; the images originate from the
          ICDAR 2019 competition, whose own terms also apply.
Access  : Hugging Face (datasets library) or manual download.

This adapter treats SROIE as an invoice-like receipt benchmark.
It is NOT a general invoice dataset — receipts are a specific sub-type.
Do not infer document fraud labels from this dataset.

Two layouts are read:

* Written by scripts/download_public_datasets.py from the Hugging Face columns::

    sroie/<train|test>/<key>.jpg
    sroie/<train|test>/<key>.json   # {"key","image_size","entities","words","bboxes"}

  ``words[i]`` is a text line and ``bboxes[i]`` its [x1, y1, x2, y2] pixel box.

* Original competition files: <id>.jpg, <id>.txt (``x1,y1,...,x4,y4,text``) and
  <id>_key.json (company, date, address, total).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

from public_datasets.adapters.base_adapter import IMAGE_SUFFIXES, BaseAdapter, DatasetNotFoundError
from public_datasets.normalization.normalize_annotations import (
    normalize_amount,
    normalize_date,
    normalize_text,
)
from public_datasets.normalization.schema import (
    DatasetSplit,
    NormalizedSample,
    TextBlock,
)

logger = logging.getLogger(__name__)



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
        wanted = {self.split} if self.split else set(mapping.keys())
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

    def _parse_txt(self, txt_path: Path) -> tuple[list[TextBlock], list[str]]:
        """Parse a competition OCR file; returns (blocks, original lines)."""
        lines = txt_path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        blocks: list[TextBlock] = []
        for line in lines:
            parts = line.strip().split(",", 8)
            if len(parts) == 9 and parts[8].strip():
                blocks.append(TextBlock(text=parts[8].strip(), bbox=self._bbox(parts[:8])))
        return blocks, lines

    def _load_annotations(self, split_dir: Path, stem: str) -> tuple[list[TextBlock], dict, dict]:
        """Return (blocks, fields, raw annotations) for either layout."""
        hf_path = split_dir / f"{stem}.json"
        if hf_path.exists():
            data = self._read_json(hf_path) or {}
            words, boxes = data.get("words") or [], data.get("bboxes") or []
            if len(words) != len(boxes):
                logger.warning("[sroie] %s: %d words but %d boxes; boxes ignored.",
                               stem, len(words), len(boxes))
                boxes = [[]] * len(words)
            blocks = [TextBlock(text=str(w).strip(), bbox=self._bbox(b))
                      for w, b in zip(words, boxes) if str(w).strip()]
            return blocks, data.get("entities") or {}, data
        raw: dict = {}
        blocks: list[TextBlock] = []
        txt_path, key_path = split_dir / f"{stem}.txt", split_dir / f"{stem}_key.json"
        if txt_path.exists():
            blocks, raw["ocr_lines"] = self._parse_txt(txt_path)
        fields = (self._read_json(key_path) or {}) if key_path.exists() else {}
        raw["fields"] = fields
        return blocks, fields, raw

    def _iter_raw(self) -> Iterator[NormalizedSample]:
        for split_name, split_enum, split_dir in self._splits():
            for img_path in sorted(p for p in split_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
                stem = img_path.stem
                text_blocks, raw_fields, raw = self._load_annotations(split_dir, stem)

                # Normalize structured fields
                normalized_fields: dict[str, str | None] = {}
                if raw_fields.get("company"):
                    normalized_fields["company"] = normalize_text(raw_fields["company"])
                if raw_fields.get("date"):
                    normalized_fields["date"] = normalize_date(raw_fields["date"]) or normalize_text(raw_fields["date"])
                if raw_fields.get("address"):
                    normalized_fields["address"] = normalize_text(raw_fields["address"])
                if raw_fields.get("total"):
                    normalized_fields["total_amount"] = normalize_amount(raw_fields["total"]) or normalize_text(raw_fields["total"])

                ocr_gt = " ".join(b.text for b in text_blocks) if text_blocks else None
                bboxes = [b.bbox for b in text_blocks if b.bbox is not None]

                yield NormalizedSample(
                    sample_id=f"sroie_{split_name}_{stem}",
                    dataset_name=self.DATASET_NAME,
                    source_image_path=img_path.relative_to(self.dataset_root).as_posix(),
                    document_type="invoice",   # receipt treated as invoice-like
                    split=split_enum,
                    ocr_ground_truth=ocr_gt,
                    text_blocks=text_blocks,
                    bounding_boxes=bboxes,
                    normalized_fields=normalized_fields,
                    raw_annotations=raw,
                    classification_label="receipt",
                    metadata={"bbox_level": "line", "note": "SROIE receipts are not general invoices."},
                )
