"""MIDV-500 dataset adapter.

MIDV-500 — Mobile Identity Document Video Dataset
Source  : https://arxiv.org/abs/1807.05786
          Download: https://arxiv.org/abs/1807.05786 (see paper for access link)
          Alternative mirror: http://l3i-share.univ-lr.fr/MIDV500/midv500.html
Licence : Free for academic and non-commercial research use.
          Cite the paper when publishing results using this dataset.
Access  : Manual download required; see dataset README for instructions.

MIDV-500 is a video-based dataset of 50 identity document types (500 clips).
This adapter works on the extracted still-frame version.

WARNING: Do not use real personal identity documents. MIDV-500 uses
synthesized/template documents for academic purposes.

Expected layout after extraction::

    midv500/
        images/
            <doc_type>/                     # e.g. "alb_id", "aus_passport"
                <clip_name>/
                    <frame>.tif
        ground_truth/
            <doc_type>/
                <clip_name>.json            # or per-frame JSON

Ground-truth JSON structure varies; this adapter extracts what is
available without fabricating absent fields.

Doxis mapping: document_type → identity_document
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator

from public_datasets.adapters.base_adapter import BaseAdapter, DatasetNotFoundError
from public_datasets.normalization.normalize_annotations import normalize_date, normalize_text
from public_datasets.normalization.schema import (
    DatasetSplit,
    NormalizedBoundingBox,
    NormalizedSample,
    TextBlock,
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

    @staticmethod
    def _parse_gt(gt_path: Path) -> tuple[dict, dict[str, str | None]]:
        """Return (raw_annotations, normalized_fields)."""
        try:
            with gt_path.open(encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("[midv500] Cannot parse GT %s: %s", gt_path, exc)
            return {}, {}

        # MIDV-500 ground truth may be a flat dict or nested; handle both
        if isinstance(data, dict):
            flat = data
        elif isinstance(data, list) and data and isinstance(data[0], dict):
            flat = data[0]
        else:
            return data if isinstance(data, dict) else {}, {}

        normalized: dict[str, str | None] = {}
        for key in MIDV500Adapter._FIELD_KEYS:
            val = flat.get(key)
            if val is None:
                continue
            if "date" in key:
                normalized[key] = normalize_date(str(val))
            else:
                normalized[key] = normalize_text(str(val))

        return flat, normalized

    def _iter_raw(self) -> Iterator[NormalizedSample]:
        images_dir = self._require_images_dir()

        # Iterate: images/<doc_type>/<clip>/<frame>.*
        doc_type_dirs = sorted(d for d in images_dir.iterdir() if d.is_dir())
        if not doc_type_dirs:
            raise DatasetNotFoundError(
                f"[midv500] images directory is empty: {images_dir}"
            )

        for doc_type_dir in doc_type_dirs:
            doc_type_name = doc_type_dir.name
            clip_dirs = sorted(d for d in doc_type_dir.iterdir() if d.is_dir())

            for clip_dir in clip_dirs:
                clip_name = clip_dir.name
                frame_files = sorted(
                    f for f in clip_dir.iterdir()
                    if f.is_file() and f.suffix.lower() in {".tif", ".tiff", ".jpg", ".png"}
                )
                if not frame_files:
                    continue

                gt_path = self._gt_path_for(doc_type_name, clip_name)
                raw_ann, normalized_fields = {}, {}
                if gt_path:
                    raw_ann, normalized_fields = self._parse_gt(gt_path)

                # Use first frame as representative image
                first_frame = frame_files[0]
                rel_img = str(first_frame.relative_to(self.dataset_root))

                yield NormalizedSample(
                    sample_id=f"midv500_{doc_type_name}_{clip_name}",
                    dataset_name=self.DATASET_NAME,
                    source_image_path=rel_img,
                    document_type="identity_document",
                    split=DatasetSplit.UNKNOWN,   # MIDV-500 has no official train/test split
                    ocr_ground_truth=None,         # No standalone OCR GT; fields are GT
                    text_blocks=[],
                    bounding_boxes=[],
                    normalized_fields=normalized_fields,
                    raw_annotations=raw_ann,
                    classification_label=doc_type_name,
                    metadata={
                        "doc_type": doc_type_name,
                        "clip": clip_name,
                        "frame_count": len(frame_files),
                        "note": "MIDV-500 uses academic template documents, not real personal data.",
                    },
                )
