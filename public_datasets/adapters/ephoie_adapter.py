"""EPHOIE dataset adapter (optional).

EPHOIE — Exam Paper Head OCR and Information Extraction
Source  : https://github.com/HCIILAB/EPHOIE
Licence : Non-commercial research only.
Access  : Application required (signed, institution-stamped form; the archive is
          password protected). Doxis never downloads it.

IMPORTANT LIMITATION:
EPHOIE contains Chinese examination paper header regions. It is NOT
equivalent to academic marksheets (grade records). Key differences:

- EPHOIE: OCR and key-value extraction from exam paper HEADERS
           (student name, student ID, school, subject, date, score)
- Doxis academic_marksheet: full marksheet with subject-wise grades,
           institution details, aggregate scores

Use EPHOIE only for OCR and header-field extraction benchmarks.
Do not conflate EPHOIE performance with marksheet verification performance.

The upstream label schema is not publicly documented and was NOT verified against
real files. The adapter reads the interchange layout below; convert an approved copy
to it. Unknown (e.g. numeric) labels are kept on the text block and never guessed.

    ephoie/images/<id>.jpg
    ephoie/labels/<id>.json   {"text_boxes": [{"text", "box": [4 or 8 numbers], "label"}]}
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

from public_datasets.adapters.base_adapter import BaseAdapter, DatasetNotFoundError
from public_datasets.normalization.normalize_annotations import normalize_date, normalize_text
from public_datasets.normalization.schema import (
    DatasetSplit,
    NormalizedSample,
    TextBlock,
)

logger = logging.getLogger(__name__)

_EPHOIE_TO_DOXIS = {
    "name": "student_name",
    "studentid": "student_id",
    "school": "school",
    "subject": "subject",
    "date": "exam_date",
    "score": "score",
    "class": "class",
    "teacher": "teacher",
}


class EPHOIEAdapter(BaseAdapter):
    """Adapter for the EPHOIE exam-paper OCR dataset (optional)."""

    DATASET_NAME = "ephoie"

    def _iter_raw(self) -> Iterator[NormalizedSample]:
        img_dir = self.dataset_root / "images"
        lbl_dir = self.dataset_root / "labels"

        # Accept alternative directory names
        if not img_dir.exists():
            for alt in ("image", "imgs", "data/images"):
                candidate = self.dataset_root / alt
                if candidate.exists():
                    img_dir = candidate
                    break
        if not lbl_dir.exists():
            for alt in ("label", "annotations", "data/labels"):
                candidate = self.dataset_root / alt
                if candidate.exists():
                    lbl_dir = candidate
                    break

        if not lbl_dir.exists():
            raise DatasetNotFoundError(
                f"[ephoie] Label directory not found under {self.dataset_root}. "
                "Run: python scripts/download_public_datasets.py --datasets ephoie"
            )

        for lbl_path in sorted(lbl_dir.glob("*.json")):
            stem = lbl_path.stem

            data = self._read_json(lbl_path)
            if data is None:
                continue

            text_boxes = data.get("text_boxes", [])
            if not isinstance(text_boxes, list):
                # Try alternate key
                text_boxes = data.get("annotations", [])

            text_blocks: list[TextBlock] = []
            normalized_fields: dict[str, str | None] = {}

            for box in text_boxes:
                if not isinstance(box, dict):
                    continue
                text = normalize_text(box.get("text", ""))
                if not text:
                    continue
                bbox = self._bbox(box.get("box") or [])
                raw_label = str(box.get("label", "")).lower().replace(" ", "").replace("_", "")
                text_blocks.append(TextBlock(text=text, bbox=bbox, label=raw_label))
                doxis_key = _EPHOIE_TO_DOXIS.get(raw_label)
                if doxis_key:
                    if "date" in doxis_key:
                        normalized_fields[doxis_key] = normalize_date(text) or text
                    else:
                        normalized_fields[doxis_key] = text

            ocr_gt = " ".join(b.text for b in text_blocks) or None
            bboxes = [b.bbox for b in text_blocks if b.bbox is not None]
            rel_img = self._find_image(img_dir, stem)

            yield NormalizedSample(
                sample_id=f"ephoie_{stem}",
                dataset_name=self.DATASET_NAME,
                source_image_path=rel_img,
                document_type="other",  # exam header, NOT a marksheet
                split=DatasetSplit.UNKNOWN,
                ocr_ground_truth=ocr_gt,
                text_blocks=text_blocks,
                bounding_boxes=bboxes,
                normalized_fields=normalized_fields,
                raw_annotations=data,
                classification_label=None,  # no Doxis class corresponds to it
                metadata={
                    "bbox_level": "line", "language": "zh",
                    "note": (
                        "EPHOIE contains Chinese exam paper headers. "
                        "This is NOT equivalent to a full academic marksheet."
                    )
                },
            )
