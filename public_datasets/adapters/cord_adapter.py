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

import logging
from pathlib import Path
from typing import Iterator

from public_datasets.adapters.base_adapter import BaseAdapter, DatasetNotFoundError
from public_datasets.normalization.normalize_annotations import normalize_amount, normalize_text
from public_datasets.normalization.schema import (
    DatasetSplit,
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
    "sub_total.subtotal_price": "subtotal_amount",
    "sub_total.tax_price": "tax_amount",
    "total.tip": "tip_amount",
}
# menu.* categories repeat once per line item, so they have no single value. They
# stay available as labelled text_blocks and raw_annotations but are not scored.


class CORDAdapter(BaseAdapter):
    """Adapter for the CORD receipt parsing dataset."""

    DATASET_NAME = "cord"

    def _splits(self) -> list[tuple[str, DatasetSplit, Path]]:
        wanted_splits = {"dev" if self.split == "validation" else self.split} if self.split else set(_SPLIT_MAP)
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

    @classmethod
    def _quad_to_bbox(cls, quad: dict):
        return cls._bbox([quad.get(k) for k in ("x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4")])

    def _parse_annotation(self, data: dict) -> tuple[list[TextBlock], dict[str, str]]:
        text_blocks: list[TextBlock] = []
        values: dict[str, list[str]] = {}
        for line in data.get("valid_line") or []:
            category = line.get("category", "")
            parts = []
            for word in line.get("words") or []:
                text = normalize_text(word.get("text", ""))
                if not text:
                    continue
                text_blocks.append(TextBlock(text=text, bbox=self._quad_to_bbox(word.get("quad") or {}),
                                             label=category))
                # is_key marks the printed label ("TOTAL"), which is not part of the value.
                if not word.get("is_key"):
                    parts.append(text)
            if category in _FIELD_MAP and parts:
                values.setdefault(_FIELD_MAP[category], []).append(" ".join(parts))
        fields = {}
        for name, found in values.items():
            if len(found) == 1:  # several values for one field: no unique ground truth
                fields[name] = normalize_amount(found[0], grouping_only=True) or found[0]
        return text_blocks, fields

    def _iter_raw(self) -> Iterator[NormalizedSample]:
        for split_name, split_enum, split_dir in self._splits():
            json_dir = split_dir / "json"
            img_dir = split_dir / "image"
            if not json_dir.exists():
                logger.warning("[cord] json/ not found in %s", split_dir)
                continue

            for json_path in sorted(json_dir.glob("*.json")):
                stem = json_path.stem
                raw_data = self._read_json(json_path)
                if raw_data is None:
                    continue
                text_blocks, normalized_fields = self._parse_annotation(raw_data)

                ocr_gt = " ".join(b.text for b in text_blocks) or None
                bboxes = [b.bbox for b in text_blocks if b.bbox is not None]
                rel_img = self._find_image(img_dir, stem)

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
                    metadata={"json_path": json_path.relative_to(self.dataset_root).as_posix(),
                              "bbox_level": "word", "grouping_only_amounts": True},
                )
