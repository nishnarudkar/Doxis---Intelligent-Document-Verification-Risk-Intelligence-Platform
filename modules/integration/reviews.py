"""Human review marks, stored locally and kept apart from the machine-generated report."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, get_args

from config.settings import REPORTS_DIR
from pydantic import Field
from schemas.common import DoxisBaseModel

# Deliberately no "authentic" or "fraudulent": Doxis records workflow state, not verdicts.
ReviewStatus = Literal["needs_review", "in_review", "review_completed"]
REVIEW_STATUSES: tuple[str, ...] = get_args(ReviewStatus)


class ReviewMark(DoxisBaseModel):
    source_file_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    filename: str
    status: ReviewStatus
    note: str = Field(default="", max_length=2000)
    marked_at: str


def _path(file_hash: str, root: Path | None) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", file_hash):
        raise ValueError("Invalid file hash")
    return (root or REPORTS_DIR / "reviews") / f"{file_hash}.json"


def save_mark(file_hash: str, filename: str, status: str, note: str = "", root: Path | None = None) -> ReviewMark:
    """Append a mark; earlier marks are kept as history."""
    path = _path(file_hash, root)
    mark = ReviewMark(source_file_hash=file_hash, filename=filename, status=status, note=note,
                      marked_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    history = [m.model_dump() for m in load_marks(file_hash, root)] + [mark.model_dump()]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return mark


def load_marks(file_hash: str, root: Path | None = None) -> list[ReviewMark]:
    path = _path(file_hash, root)
    if not path.exists():
        return []
    return [ReviewMark.model_validate(m) for m in json.loads(path.read_text(encoding="utf-8"))]
