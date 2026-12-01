"""CORD (Consolidated Receipt Dataset) adapter.

CORD — Consolidated Receipt Dataset for Post-OCR Parsing
Source  : https://github.com/clovaai/cord
          Also on HuggingFace: https://huggingface.co/datasets/naver-clova-ix/cord-v2
Licence : CC BY 4.0 (see https://github.com/clovaai/cord/blob/master/LICENSE)
Access  : Free; available via HuggingFace datasets or direct GitHub download.

CORD provides richly annotated receipt images with hierarchical semantic fields.

Dataset layout::

    cord/
        train/
            image/   <id>.png
            json/    <id>.json
        dev/
            image/
            json/
        test/
            image/
            json/

Each JSON has::

    {
        "meta": {"image": {"width": w, "height": h}},
        "valid_line": [
            {
                "words": [
                    {"quad": {"x1":..,"y1":..,"x2":..,"y2":..,"x3":..,"y3":..,"x4":..,"y4":..},
                     "is_key": 0|1, "row_id": int, "text": "...", "confidence": 0-1}
                ],
                "category": "menu.nm|menu.cnt|total.total_price|...",
                "group_id": int
            }
        ]
    }

Doxis mapping:
- Document type    → invoice (receipt)
- normalized_fields → flattened CORD semantic categories
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator

from public_datasets.adapters.base_adapter import BaseAdapter, DatasetNotFoundError
from public_datasets.normalization.normalize_annotations import normalize_amount, normalize_text
from public_datasets.normalization.schema import (
    DatasetSplit,
    NormalizedBoundingBox,
    NormalizedSample,
    TextBlock,
)

logger = logging.getLogger(__name__)

_SPLIT_MAP = {
    "train": DatasetSplit.TRAIN,
    "dev": DatasetSplit.VALIDATION,
    "test": DatasetSplit.TEST,
}

# CORD semantic categories that map to Doxis extraction fields
_FIELD_MAP = {
    "total.total_price": "total_amount",
    "total.subtotal_price": "subtotal_amount",
    "total.tax_price": "tax_amount",
    "total.tip": "tip_amount",
    "menu.nm": "menu_item_name",
    "menu.price": "menu_item_price",
    "menu.cnt": "menu_item_count",
}


class CORDAdapter(BaseAdapter):
    """Adapter for the CORD receipt parsing dataset."""

    DATASET_NAME = "cord"

    def _splits(self) -> list[tuple[str, DatasetSplit, Path]]:
        wanted_splits = {self.split} if self.split in _SPLIT_MAP else set(_SPLIT_MAP.keys())
        result = []
        for name, enum in _SPLIT_MAP.items():
            if name not in wanted_splits:
                continue
            p = self.dataset_root / name
            if p.exists():
                result.append((name, enum, p))
        if not result:
            raise DatasetNotFoundError(
                f"[cord] No split directories found under {self.dataset_root}. "
                "Run: python scripts/download_public_datasets.py --datasets cord"
            )
        return result

    @staticmethod
    def _quad_to_bbox(quad: dict) -> NormalizedBoundingBox | None:
        try:
            xs = [float(quad[k]) for k in ("x1", "x2", "x3", "x4")]
            ys = [float(quad[k]) for k in ("y1", "y2", "y3", "y4")]
            return NormalizedBoundingBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys))
        except (KeyError, TypeError, ValueError):
            return None

    def _parse_annotation(self, json_path: Path) -> tuple[list[TextBlock], dict]:
        with json_path.open(encoding="utf-8") as fh:
            data = json.load(fh)

        text_blocks: list[TextBlock] = []
        field_accumulator: dict[str, list[str]] = {}

        for line in data.get("valid_line", []):
            category = line.get("category", "")
            for word in line.get("words", []):
                text = normalize_text(word.get("text", ""))
                if not text:
                    continue
                quad = word.get("quad", {})
                bbox = self._quad_to_bbox(quad)
                try:
                    conf = float(word.get("confidence", -1))
                    conf = max(0.0, min(1.0, conf)) if conf >= 0 else None
                except (TypeError, ValueError):
                    conf = None
                text_blocks.append(TextBlock(text=text, bbox=bbox, label=category, confidence=conf))
                doxis_field = _FIELD_MAP.get(category)
                if doxis_field:
                    field_accumulator.setdefault(doxis_field, []).append(text)

        # Collapse multi-word field values
        normalized_fields: dict[str, str | None] = {}
        for field, parts in field_accumulator.items():
            joined = " ".join(parts)
            if "amount" in field or "price" in field:
                normalized_fields[field] = normalize_amount(joined)
            else:
                normalized_fields[field] = joined

        return text_blocks, normalized_fields

    def _iter_raw(self) -> Iterator[NormalizedSample]:
        for split_name, split_enum, split_dir in self._splits():
            json_dir = split_dir / "json"
            img_dir = split_dir / "image"
            if not json_dir.exists():
                logger.warning("[cord] json/ not found in %s", split_dir)
                continue

            for json_path in sorted(json_dir.glob("*.json")):
                stem = json_path.stem
                img_path = img_dir / f"{stem}.png"

                try:
                    with json_path.open(encoding="utf-8") as fh:
                        raw_data = json.load(fh)
                    text_blocks, normalized_fields = self._parse_annotation(json_path)
                except (json.JSONDecodeError, OSError) as exc:
                    logger.warning("[cord] Cannot parse %s: %s", json_path, exc)
                    continue

                ocr_gt = " ".join(b.text for b in text_blocks) or None
                bboxes = [b.bbox for b in text_blocks if b.bbox is not None]
                rel_img = str(img_path.relative_to(self.dataset_root)) if img_path.exists() else None

                yield NormalizedSample(
                    sample_id=f"cord_{split_name}_{stem}",
                    dataset_name=self.DATASET_NAME,
                    source_image_path=rel_img,
                    document_type="invoice",
                    split=split_enum,
                    ocr_ground_truth=ocr_gt,
                    text_blocks=text_blocks,
                    bounding_boxes=bboxes,
                    normalized_fields=normalized_fields,
                    raw_annotations=raw_data,
                    classification_label="receipt",
                    metadata={"json_path": str(json_path)},
                )
