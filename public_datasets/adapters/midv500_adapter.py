"""MIDV-500 dataset adapter.

MIDV-500 — Mobile Identity Document Video Dataset
Source  : https://arxiv.org/abs/1807.05786
          Download: https://arxiv.org/abs/1807.05786 (see paper for access link)
          Alternative mirror: http://l3i-share.univ-lr.fr/MIDV500/midv500.html
Licence : Source document images are public domain or under public copyright
          licences (per the paper). Check terms before redistribution; cite the paper.
Access  : Manual download (ftp://smartengines.com/midv-500/).

WARNING: Do not add real personal identity documents.

Native layout (one directory per document type)::

    midv500/<NN_doc>/images/<CLIP>/<frame>.tif
    midv500/<NN_doc>/ground_truth/<CLIP>/<frame>.json   {"quad": [[x, y] * 4]}
    midv500/<NN_doc>/ground_truth/<NN_doc>.json
        {"field01": {"value": "...", "quad": [...]}, ...}

Native field names are positional (field01...), so they carry no semantic meaning
and are NOT mapped to Doxis fields. Their values are exposed as
``metadata["ocr_value_targets"]`` (does the OCR text contain them?). They are only a
partial transcription, so CER/WER is not supported. ``document_quad`` preserves the
annotated corners; Doxis has no perspective-correction output to score against yet.

A simplified layout images/<doc>/<clip>/<frame> + ground_truth/<doc>/<clip>.json
with semantic keys (name, surname, birth_date, ...) is read as well.
The native layout has not been exercised on a downloaded copy of MIDV-500.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

from public_datasets.adapters.base_adapter import IMAGE_SUFFIXES, BaseAdapter, DatasetNotFoundError
from public_datasets.normalization.normalize_annotations import normalize_date, normalize_text
from public_datasets.normalization.schema import (
    DatasetSplit,
    NormalizedSample,
)

logger = logging.getLogger(__name__)


class MIDV500Adapter(BaseAdapter):
    """Adapter for the MIDV-500 identity document dataset."""

    DATASET_NAME = "midv500"

    # Fields commonly present in MIDV-500 annotations
    _FIELD_KEYS = ("surname", "name", "patronymic", "sex", "birth_date",
                   "expiry_date", "series_and_number", "nationality", "mrz")

    def _require_images_dir(self) -> Path:
        # Accept both "images" and "data" (some mirrors use different names)
        for candidate in ("images", "data", "clips"):
            p = self.dataset_root / candidate
            if p.exists():
                return p
        raise DatasetNotFoundError(
            f"[midv500] No images directory found under {self.dataset_root}. "
            "Run: python scripts/download_public_datasets.py --datasets midv500"
        )

    def _gt_path_for(self, doc_type: str, clip_name: str) -> Path | None:
        """Locate a ground-truth JSON for a given clip, returning None if absent."""
        for subdir in ("ground_truth", "gt", "annotations"):
            gt = self.dataset_root / subdir / doc_type / f"{clip_name}.json"
            if gt.exists():
                return gt
        return None

    def _semantic_fields(self, gt: dict) -> dict[str, str]:
        fields = {}
        for key in self._FIELD_KEYS:
            if gt.get(key):
                text = normalize_text(str(gt[key]))
                fields[key] = (normalize_date(text) or text) if "date" in key else text
        return fields

    @staticmethod
    def _frames(clip_dir: Path) -> list[Path]:
        return sorted(f for f in clip_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES)

    def _sample(self, doc: str, clip: str, frames: list[Path], raw: dict, fields: dict,
                metadata: dict) -> NormalizedSample:
        return NormalizedSample(
            sample_id=f"midv500_{doc}_{clip}",
            dataset_name=self.DATASET_NAME,
            # One representative frame per clip; frames of a clip are near-duplicates.
            source_image_path=frames[0].relative_to(self.dataset_root).as_posix(),
            document_type="identity_document",
            split=DatasetSplit.UNKNOWN,  # no official split
            normalized_fields=fields,
            raw_annotations=raw,
            classification_label=doc,
            metadata={"doc_type": doc, "clip": clip, "frame_count": len(frames), **metadata},
        )

    def _iter_native(self, doc_dirs: list[Path]) -> Iterator[NormalizedSample]:
        for doc_dir in doc_dirs:
            gt_dir = doc_dir / "ground_truth"
            doc_gt_path = gt_dir / f"{doc_dir.name}.json"
            doc_gt = (self._read_json(doc_gt_path) or {}) if doc_gt_path.exists() else {}
            values = [normalize_text(str(v["value"])) for k, v in sorted(doc_gt.items())
                      if k.startswith("field") and isinstance(v, dict) and v.get("value")]
            for clip_dir in sorted(d for d in (doc_dir / "images").iterdir() if d.is_dir()):
                frames = self._frames(clip_dir)
                if not frames:
                    self._skip("clip_without_frames", clip_dir)
                    continue
                frame_gt_path = gt_dir / clip_dir.name / f"{frames[0].stem}.json"
                frame_gt = (self._read_json(frame_gt_path) or {}) if frame_gt_path.exists() else {}
                yield self._sample(doc_dir.name, clip_dir.name, frames,
                                   {"document": doc_gt, "frame": frame_gt}, {},
                                   {"ocr_value_targets": values, "document_quad": frame_gt.get("quad")})

    def _iter_raw(self) -> Iterator[NormalizedSample]:
        if not self.dataset_root.is_dir():
            raise DatasetNotFoundError(f"[midv500] Not found: {self.dataset_root}")
        if self.split:
            raise DatasetNotFoundError("[midv500] The dataset has no official splits; omit --split.")
        native = sorted(d for d in self.dataset_root.iterdir()
                        if (d / "images").is_dir() and (d / "ground_truth").is_dir())
        if native:
            yield from self._iter_native(native)
            return
        for doc_dir in sorted(d for d in self._require_images_dir().iterdir() if d.is_dir()):
            for clip_dir in sorted(d for d in doc_dir.iterdir() if d.is_dir()):
                frames = self._frames(clip_dir)
                if not frames:
                    self._skip("clip_without_frames", clip_dir)
                    continue
                gt_path = self._gt_path_for(doc_dir.name, clip_dir.name)
                gt = (self._read_json(gt_path) or {}) if gt_path else {}
                yield self._sample(doc_dir.name, clip_dir.name, frames, gt, self._semantic_fields(gt), {})
