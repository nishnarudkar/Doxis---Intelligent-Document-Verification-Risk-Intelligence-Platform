"""FUNSD dataset adapter.

FUNSD (Form Understanding in Noisy Scanned Documents)
Source  : https://guillaumejaume.github.io/FUNSD/
Licence : Creative Commons Attribution 4.0 International (CC BY 4.0)
Access  : Free download from the official page; no credentials required.

Dataset layout after extraction::

    funsd/
        dataset/
            training_data/
                annotations/   <sample_id>.json
                images/        <sample_id>.png
            testing_data/
                annotations/   <sample_id>.json
                images/        <sample_id>.png

Each annotation JSON has the following structure::

    {
        "form": [
            {
                "id": 0,
                "text": "some text",
                "box": [x1, y1, x2, y2],
                "linking": [[0, 1]],
                "label": "question" | "answer" | "header" | "other",
                "words": [{"text": "word", "box": [x1, y1, x2, y2]}]
            },
            ...
        ]
    }

Doxis mapping:
- Document type  → APPLICATION (form understanding)
- Normalized fields → key-value pairs linked by FUNSD "linking" edges
- OCR ground truth → concatenation of all entity texts
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator

from public_datasets.adapters.base_adapter import BaseAdapter, DatasetNotFoundError
from public_datasets.normalization.schema import (
    DatasetSplit,
    NormalizedBoundingBox,
    NormalizedSample,
    TextBlock,
)

logger = logging.getLogger(__name__)

_SPLIT_DIRS = {
    "train": "training_data",
    "test": "testing_data",
}


class FUNSDAdapter(BaseAdapter):
    """Adapter for the FUNSD form understanding dataset."""

    DATASET_NAME = "funsd"

    def _split_dirs(self) -> list[tuple[str, Path]]:
        base = self._require_path("dataset")
        wanted = [self.split] if self.split and self.split in _SPLIT_DIRS else list(_SPLIT_DIRS.keys())
        dirs = []
        for split_name in wanted:
            split_dir = base / _SPLIT_DIRS[split_name]
            if split_dir.exists():
                dirs.append((split_name, split_dir))
            else:
                logger.warning("[funsd] Split directory not found: %s", split_dir)
        if not dirs:
            raise DatasetNotFoundError(
                f"[funsd] No split directories found under {base}. "
                "Run: python scripts/download_public_datasets.py --datasets funsd"
            )
        return dirs

    @staticmethod
    def _parse_annotation(ann_path: Path) -> dict:
        with ann_path.open(encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def _make_bbox(box: list) -> NormalizedBoundingBox | None:
        try:
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            return NormalizedBoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
        except (TypeError, ValueError, IndexError):
            return None

    def _extract_kv_pairs(self, entities: list[dict]) -> dict[str, str]:
        """Follow FUNSD linking edges to build question→answer pairs."""
        by_id = {e["id"]: e for e in entities if isinstance(e, dict) and "id" in e}
        pairs: dict[str, str] = {}
        for entity in entities:
            if entity.get("label") != "question":
                continue
            q_text = entity.get("text", "").strip()
            if not q_text:
                continue
            answers = []
            for link in entity.get("linking", []):
                # link is [src_id, dst_id]; dst should be an "answer" entity
                try:
                    dst_id = link[1]
                    dst = by_id.get(dst_id)
                    if dst and dst.get("label") == "answer":
                        answers.append(dst.get("text", "").strip())
                except (IndexError, TypeError):
                    continue
            if answers:
                pairs[q_text] = " ".join(answers)
        return pairs

    def _iter_raw(self) -> Iterator[NormalizedSample]:
        for split_name, split_dir in self._split_dirs():
            ann_dir = split_dir / "annotations"
            img_dir = split_dir / "images"
            if not ann_dir.exists():
                logger.warning("[funsd] annotations/ not found in %s", split_dir)
                continue

            split_enum = DatasetSplit.TRAIN if split_name == "train" else DatasetSplit.TEST

            for ann_path in sorted(ann_dir.glob("*.json")):
                sample_id = ann_path.stem
                try:
                    data = self._parse_annotation(ann_path)
                except (json.JSONDecodeError, OSError) as exc:
                    logger.warning("[funsd] Cannot parse %s: %s", ann_path, exc)
                    continue

                entities: list[dict] = data.get("form", [])
                if not isinstance(entities, list):
                    logger.warning("[funsd] Unexpected annotation structure in %s", ann_path)
                    continue

                # Build text blocks
                text_blocks: list[TextBlock] = []
                for entity in entities:
                    text = entity.get("text", "").strip()
                    if not text:
                        continue
                    bbox = self._make_bbox(entity.get("box", []))
                    text_blocks.append(TextBlock(
                        text=text,
                        bbox=bbox,
                        label=entity.get("label"),
                    ))

                ocr_gt = " ".join(b.text for b in text_blocks)
                bboxes = [b.bbox for b in text_blocks if b.bbox is not None]
                kv_pairs = self._extract_kv_pairs(entities)

                # Relative image path (may not exist if only annotations were downloaded)
                rel_img = str(img_dir.relative_to(self.dataset_root) / f"{sample_id}.png") \
                    if img_dir.exists() else None

                yield NormalizedSample(
                    sample_id=f"funsd_{split_name}_{sample_id}",
                    dataset_name=self.DATASET_NAME,
                    source_image_path=rel_img,
                    document_type="application",
                    split=split_enum,
                    ocr_ground_truth=ocr_gt,
                    text_blocks=text_blocks,
                    bounding_boxes=bboxes,
                    normalized_fields=kv_pairs,
                    raw_annotations=data,
                    classification_label="form",
                    metadata={"annotation_path": str(ann_path)},
                )
