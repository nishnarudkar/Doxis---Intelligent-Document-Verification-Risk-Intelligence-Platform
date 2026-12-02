"""FUNSD dataset adapter.

FUNSD (Form Understanding in Noisy Scanned Documents)
Source  : https://guillaumejaume.github.io/FUNSD/
Licence : Non-commercial, research and educational use only (see
          https://guillaumejaume.github.io/FUNSD/work/). Not CC BY.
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

import logging
from pathlib import Path
from typing import Iterator

from public_datasets.adapters.base_adapter import BaseAdapter, DatasetNotFoundError
from public_datasets.normalization.normalize_annotations import field_key
from public_datasets.normalization.schema import (
    DatasetSplit,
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
        wanted = [self.split] if self.split else list(_SPLIT_DIRS.keys())
        dirs = []
        for split_name in wanted:
            split_dir = base / _SPLIT_DIRS.get(split_name, f"{split_name}_data")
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
    def _extract_kv_pairs(entities: list[dict]) -> tuple[dict[str, str], list[str]]:
        """Follow question->answer links.

        Returns (pairs, ambiguous). A question text that repeats on one form
        (e.g. "Date") has no unique answer, so it is listed as ambiguous and not
        scored; its annotations remain in raw_annotations.
        """
        by_id = {e["id"]: e for e in entities if "id" in e}
        pairs: dict[str, str] = {}
        seen: set[str] = set()
        ambiguous: set[str] = set()
        for entity in entities:
            question = str(entity.get("text", "")).strip()
            if entity.get("label") != "question" or not field_key(question):
                continue
            answers = []
            for link in entity.get("linking", []):
                # Links are [question_id, answer_id], repeated on both entities.
                if not isinstance(link, list) or len(link) != 2 or link[0] != entity.get("id"):
                    continue
                target = by_id.get(link[1])
                if target and target.get("label") == "answer" and str(target.get("text", "")).strip():
                    answers.append(target)
            key = field_key(question)
            if key in seen:
                ambiguous.add(key)
            seen.add(key)
            if not answers:
                continue  # unanswered question: no value is annotated
            answers.sort(key=lambda a: (a.get("box") or [0, 0])[1::-1])
            pairs[question] = " ".join(a["text"].strip() for a in answers)
        kept = {q: v for q, v in pairs.items() if field_key(q) not in ambiguous}
        return kept, sorted(ambiguous)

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
                data = self._read_json(ann_path)
                if data is None:
                    continue
                entities = data.get("form")
                if not isinstance(entities, list) or not all(isinstance(e, dict) for e in entities):
                    self._skip("unexpected_annotation_structure", ann_path)
                    continue

                # Build text blocks
                text_blocks: list[TextBlock] = []
                for entity in entities:
                    text = str(entity.get("text", "")).strip()
                    if not text:
                        continue
                    bbox = self._bbox(entity.get("box", []))
                    text_blocks.append(TextBlock(
                        text=text,
                        bbox=bbox,
                        label=entity.get("label"),
                    ))

                ocr_gt = " ".join(b.text for b in text_blocks)
                bboxes = [b.bbox for b in text_blocks if b.bbox is not None]
                kv_pairs, ambiguous = self._extract_kv_pairs(entities)

                rel_img = self._find_image(img_dir, sample_id)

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
                    metadata={
                        "annotation_path": ann_path.relative_to(self.dataset_root).as_posix(),
                        "bbox_level": "line", "open_vocabulary_fields": True,
                        "ambiguous_fields": ambiguous,
                        # Business forms of many kinds; not Doxis application forms.
                        "document_scope": "generic_form",
                    },
                )
