"""File ingestion for PDF and image uploads; preserves original bytes and page images."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from modules.document_processor import process_uploaded_document
from config.settings import MAX_UPLOAD_MB, SUPPORTED_EXTENSIONS


@dataclass
class LoadedDocument:
    filename: str
    source_file_hash: str
    original_bytes: bytes
    pages: list[dict[str, Any]]

    @property
    def page_count(self) -> int:
        return len(self.pages)


class _UploadAdapter:
    """Small adapter so the existing MVP loader can be reused without Streamlit."""
    def __init__(self, filename: str, content: bytes):
        self.name = filename
        self._content = content

    def getvalue(self) -> bytes:
        return self._content


def load_document(content: bytes, filename: str, dpi: int = 220) -> LoadedDocument:
    if not content:
        raise ValueError("The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"File exceeds the configured {MAX_UPLOAD_MB} MB upload limit.")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix or 'no extension'}")

    loaded = process_uploaded_document(_UploadAdapter(filename, content), dpi=dpi)
    return LoadedDocument(
        filename=filename,
        source_file_hash=sha256(content).hexdigest(),
        original_bytes=content,
        pages=loaded["pages"],
    )
