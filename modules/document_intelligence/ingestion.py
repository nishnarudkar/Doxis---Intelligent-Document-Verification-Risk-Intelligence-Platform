"""File ingestion for PDF and image uploads; preserves original bytes and page images."""

from __future__ import annotations

import io
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

from modules.document_processor import process_uploaded_document
from config.settings import MAX_PAGES, MAX_PAGE_PIXELS, MAX_UPLOAD_MB, SUPPORTED_EXTENSIONS

_SIGNATURES = {
    ".pdf": (b"%PDF-",), ".png": (b"\x89PNG\r\n\x1a\n",), ".jpg": (b"\xff\xd8\xff",), ".jpeg": (b"\xff\xd8\xff",),
    ".tif": (b"II*\x00", b"MM\x00*"), ".tiff": (b"II*\x00", b"MM\x00*"),
}


class DocumentError(ValueError):
    """The file cannot be processed; the message is suitable for the user."""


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


def _check_content(content: bytes, suffix: str, dpi: int) -> None:
    """Reject files that are mislabelled, locked, corrupt or too large to render."""
    head = content[:1024] if suffix == ".pdf" else content[:16]
    if not any((s in head) if suffix == ".pdf" else head.startswith(s) for s in _SIGNATURES[suffix]):
        raise DocumentError(f"The file content is not a valid {suffix[1:].upper()} file.")
    try:
        if suffix == ".pdf":
            with pymupdf.open(stream=content, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise DocumentError("The PDF is password protected. Remove the password and upload it again.")
                count = len(pdf)
                # Checked before rendering: page sizes are attacker-controlled.
                sizes = [p.rect.width * p.rect.height * (dpi / 72) ** 2 for p in list(pdf)[:MAX_PAGES]]
        else:
            with Image.open(io.BytesIO(content)) as image:
                count, sizes = getattr(image, "n_frames", 1), [image.width * image.height]
    except DocumentError:
        raise
    except Exception as exc:  # parsers raise many unrelated types on corrupt input
        raise DocumentError(f"The file is corrupt or unreadable: {exc}") from exc
    if not count:
        raise DocumentError("The document contains no pages.")
    if count > MAX_PAGES:
        raise DocumentError(f"The document has {count} pages; the limit is {MAX_PAGES}.")
    if max(sizes) > MAX_PAGE_PIXELS:
        raise DocumentError("A page is too large to process safely.")


def _attach_text_layer(content: bytes, pages: list[dict[str, Any]], dpi: int) -> None:
    """Add the PDF's own text (if any) to each page, in rendered-pixel coordinates."""
    scale = dpi / 72
    with pymupdf.open(stream=content, filetype="pdf") as pdf:
        for page, target in zip(pdf, pages):
            blocks = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    text = "".join(span["text"] for span in line["spans"]).strip()
                    if text:
                        r = pymupdf.Rect(line["bbox"]) * page.rotation_matrix
                        blocks.append({"text": text, "confidence": None, "bbox": {
                            "x1": max(0.0, r.x0 * scale), "y1": max(0.0, r.y0 * scale),
                            "x2": max(0.0, r.x1 * scale), "y2": max(0.0, r.y1 * scale)}})
            target["text_layer"] = blocks


def load_document(content: bytes, filename: str, dpi: int = 220) -> LoadedDocument:
    if not content:
        raise ValueError("The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"File exceeds the configured {MAX_UPLOAD_MB} MB upload limit.")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix or 'no extension'}")

    _check_content(content, suffix, dpi)
    try:
        loaded = process_uploaded_document(_UploadAdapter(filename, content), dpi=dpi)
    except Exception as exc:
        raise DocumentError(f"The document could not be rendered: {exc}") from exc
    if suffix == ".pdf":
        _attach_text_layer(content, loaded["pages"], dpi)
    return LoadedDocument(
        filename=filename,
        source_file_hash=sha256(content).hexdigest(),
        original_bytes=content,
        pages=loaded["pages"],
    )
