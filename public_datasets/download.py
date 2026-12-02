"""Opt-in dataset download: resumable, capped and recorded.

Hugging Face datasets are streamed record by record and written in the layout their
adapter reads, so ``max_samples`` limits what is transferred and nothing is kept in a
second (Arrow) cache. Archives are fetched with HTTP range resume and extracted into a
temporary directory that is renamed only when complete.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from public_datasets.adapters.base_adapter import AdapterError, DatasetNotFoundError
from public_datasets.adapters.registry import create_adapter
from public_datasets.config import DatasetConfig

logger = logging.getLogger(__name__)

STATE_FILE = ".download_state.json"
REGISTRY_FILE = ".download_registry.json"
_RETRIES = 4
_CHUNK = 1 << 16
_IMAGE_MAGIC = {b"\x89PNG": ".png", b"\xff\xd8\xff": ".jpg", b"II*\x00": ".tif", b"MM\x00*": ".tif"}


class DownloadError(RuntimeError):
    """Download could not complete; the message says what to do."""


class ManualDownloadRequired(DownloadError):
    """The dataset must be obtained by the user (terms, application form, ...)."""


# --------------------------------------------------------------------------- state

def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise DownloadError(f"Cannot read {path} ({exc}). Delete or repair it, then retry.") from exc


def write_bytes(path: Path, data: bytes) -> None:
    """Atomic write, so an interrupted run never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_json(path: Path, data: Any) -> None:
    write_bytes(path, json.dumps(data, indent=2, ensure_ascii=False, default=str).encode("utf-8"))


def record_provenance(datasets_root: Path, cfg: DatasetConfig, **details: Any) -> None:
    registry_path = datasets_root / REGISTRY_FILE
    registry = read_json(registry_path)
    registry[cfg.name] = {
        "source": cfg.source_url, "download_location": cfg.hf_repo or cfg.download_url,
        "licence": cfg.licence, "licence_url": cfg.licence_url, "local_dir": cfg.local_dir,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **details,
    }
    write_json(registry_path, registry)


def is_present(cfg: DatasetConfig, root: Path) -> bool:
    """True when the adapter can read at least one sample."""
    try:
        return bool(create_adapter(cfg.name, root, max_samples=1).load_samples())
    except (DatasetNotFoundError, AdapterError):
        return False


# --------------------------------------------------------------------------- archives

def fetch(url: str, dest: Path, *, opener: Callable = urllib.request.urlopen,
          sleep: Callable[[float], None] = time.sleep) -> str:
    """Download ``url`` to ``dest`` with retry and resume; return its SHA-256."""
    part = dest.with_name(dest.name + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, _RETRIES + 1):
        offset = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        try:
            with opener(request, timeout=60) as response:
                resumed = offset and getattr(response, "status", 200) == 206
                length = response.headers.get("Content-Length")
                expected = int(length) + (offset if resumed else 0) if length else None
                with part.open("ab" if resumed else "wb") as fh:
                    while chunk := response.read(_CHUNK):
                        fh.write(chunk)
            size = part.stat().st_size
            if expected is None or size == expected:
                os.replace(part, dest)
                with dest.open("rb") as fh:
                    return hashlib.file_digest(fh, "sha256").hexdigest()
            error: Exception = OSError(f"connection closed after {size} of {expected} bytes")
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                part.unlink(missing_ok=True)  # stale partial file: start over
            elif exc.code in (401, 403):
                raise DownloadError(f"Access denied (HTTP {exc.code}) for {url}. Check the source page.") from exc
            elif exc.code in (404, 410):
                raise DownloadError(f"Not available any more (HTTP {exc.code}): {url}") from exc
            error = exc
        except (urllib.error.URLError, OSError) as exc:
            error = exc
        if attempt < _RETRIES:
            logger.warning("Attempt %d/%d failed (%s); retrying.", attempt, _RETRIES, error)
            sleep(2 ** attempt)
    raise DownloadError(f"Download failed after {_RETRIES} attempts: {error}. Run the command again to resume.")


def extract_zip(archive: Path, root: Path) -> None:
    """Extract next to ``root``, then move into place once everything succeeded."""
    tmp = root.with_name(root.name + ".extracting")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                name = info.filename.replace("\\", "/")
                if name.startswith("/") or ":" in name or ".." in name.split("/"):
                    raise DownloadError(f"Refusing archive with unsafe path: {info.filename!r}")
            # macOS resource forks would otherwise be picked up as annotations.
            zf.extractall(tmp, [n for n in zf.namelist() if not n.startswith("__MACOSX/")])
    except zipfile.BadZipFile as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        archive.unlink(missing_ok=True)
        raise DownloadError(f"The downloaded file is not a valid ZIP archive ({exc}). Run again.") from exc
    root.mkdir(parents=True, exist_ok=True)
    for item in tmp.iterdir():
        if (root / item.name).exists():
            raise DownloadError(f"{root / item.name} already exists; move it away and retry.")
        shutil.move(str(item), str(root / item.name))
    tmp.rmdir()


# --------------------------------------------------------------------------- Hugging Face

def _image_bytes(record: dict[str, Any]) -> tuple[bytes, str]:
    image = record.get("image")
    data = image.get("bytes") if isinstance(image, dict) else None
    if not data and isinstance(image, dict) and image.get("path") and Path(image["path"]).is_file():
        data = Path(image["path"]).read_bytes()
    if not data:
        raise DownloadError("Record has no image bytes; the dataset's columns may have changed.")
    ext = next((e for magic, e in _IMAGE_MAGIC.items() if data.startswith(magic)), None)
    if ext is None:
        raise DownloadError(f"Unrecognised image format (first bytes {data[:4]!r}).")
    return data, ext


def _require(record: dict[str, Any], *columns: str) -> None:
    missing = [c for c in columns if c not in record]
    if missing:
        raise DownloadError(f"Expected column(s) {missing} not found; the dataset's columns may have changed.")


def _write_sroie(root: Path, split: str, index: int, record: dict[str, Any]) -> None:
    _require(record, "key", "entities", "words", "bboxes")
    data, ext = _image_bytes(record)
    key = str(record["key"])
    if not key or not all(c.isalnum() or c in "-_()" for c in key):
        raise DownloadError(f"Unsafe record key {key!r}")
    write_json(root / split / f"{key}.json", {k: v for k, v in record.items() if k != "image"})
    write_bytes(root / split / f"{key}{ext}", data)  # image last: the adapter lists images


def _write_cord(root: Path, split: str, index: int, record: dict[str, Any]) -> None:
    _require(record, "ground_truth")
    data, ext = _image_bytes(record)
    folder = root / {"validation": "dev"}.get(split, split)
    write_bytes(folder / "image" / f"{index:05d}{ext}", data)
    write_json(folder / "json" / f"{index:05d}.json", json.loads(record["ground_truth"]))


def _write_rvl_cdip(root: Path, split: str, index: int, record: dict[str, Any]) -> None:
    _require(record, "label")
    data, ext = _image_bytes(record)
    write_bytes(root / "images" / split / f"{index:06d}{ext}", data)
    label_file = root / "labels" / f"{'val' if split == 'validation' else split}.txt"
    # Keep exactly `index` lines so a resumed run never duplicates one.
    lines = label_file.read_text(encoding="utf-8").splitlines()[:index] if label_file.exists() else []
    if len(lines) != index:
        raise DownloadError(f"{label_file} is incomplete; delete {root} and retry.")
    if index and len(label_file.read_text(encoding="utf-8").splitlines()) != index:
        write_bytes(label_file, ("\n".join(lines) + "\n").encode())
    label_file.parent.mkdir(parents=True, exist_ok=True)
    with label_file.open("w" if not index else "a", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{split}/{index:06d}{ext} {int(record['label'])}\n")


HF_WRITERS: dict[str, Callable[[Path, str, int, dict[str, Any]], None]] = {
    "sroie": _write_sroie, "cord": _write_cord, "rvl_cdip": _write_rvl_cdip,
}


def hf_revision(repo: str) -> str:
    from huggingface_hub import HfApi
    return HfApi().dataset_info(repo).sha


def hf_stream(repo: str, split: str, revision: str, start: int) -> Iterable[dict[str, Any]]:
    from datasets import Image, load_dataset
    stream = load_dataset(repo, split=split, revision=revision, streaming=True)
    return stream.cast_column("image", Image(decode=False)).skip(start)


def download_hf(cfg: DatasetConfig, root: Path, max_samples: int | None, splits: list[str],
                *, stream: Callable = hf_stream, revision: Callable[[str], str] = hf_revision) -> dict[str, Any]:
    """Write up to ``max_samples`` records in total; continues an interrupted run."""
    writer = HF_WRITERS.get(cfg.name)
    if writer is None:
        raise DownloadError(f"[{cfg.name}] no Hugging Face writer is implemented.")
    state = read_json(root / STATE_FILE)
    try:
        # Pin the revision so that a resumed download cannot mix dataset versions.
        sha = state.get("revision") or revision(cfg.hf_repo)
        state = {"revision": sha, "splits": state.get("splits", {})}
        remaining = max_samples
        for split in splits:
            entry = state["splits"].setdefault(split, {"written": 0, "exhausted": False})
            if remaining is not None:
                remaining -= entry["written"]
            if entry["exhausted"] or (remaining is not None and remaining <= 0):
                continue
            iterator = iter(stream(cfg.hf_repo, split, sha, entry["written"]))
            while remaining is None or remaining > 0:
                record = next(iterator, None)
                if record is None:
                    entry["exhausted"] = True
                    break
                writer(root, split, entry["written"], record)
                entry["written"] += 1
                if remaining is not None:
                    remaining -= 1
                write_json(root / STATE_FILE, state)
            write_json(root / STATE_FILE, state)
    except ImportError as exc:
        raise DownloadError("The 'datasets' package is required for this dataset. "
                            "Run: pip install -r requirements-eval.txt") from exc
    except DownloadError:
        raise
    except Exception as exc:  # the HF stack raises many unrelated exception types
        text = f"{type(exc).__name__}: {exc}"
        hint = "Check your connection and run the command again to resume."
        if any(s in text for s in ("401", "403", "Gated", "Unauthorized")):
            hint = ("The dataset needs credentials: accept its terms on the Hugging Face page and run "
                    "'huggingface-cli login' yourself.")
        elif "script" in text.lower():
            hint = ("This repository uses a loading script, which recent 'datasets' versions do not run. "
                    "Obtain the data from the source page and use the layout in the adapter's docstring.")
        elif "404" in text or "NotFound" in text:
            hint = f"The dataset is unavailable; check {cfg.source_url}."
        raise DownloadError(f"{text}\n{hint}") from exc
    return state


# --------------------------------------------------------------------------- entry point

def download_dataset(cfg: DatasetConfig, project_root: Path, max_samples: int | None = None,
                     splits: list[str] | None = None, dry_run: bool = False, **hf_hooks: Any) -> str:
    """Download one dataset. Returns "downloaded", "already_present" or "dry_run"."""
    root = project_root / cfg.local_dir
    cap = max_samples if max_samples is not None else cfg.default_max_samples
    if cap is not None and cap < 1:
        raise DownloadError("--max-samples must be at least 1")
    if cfg.name == "rvl_cdip" and cap is None:
        raise DownloadError("RVL-CDIP requires a sample cap.")

    if cfg.download_method == "manual":
        if is_present(cfg, root):
            return "already_present"
        raise ManualDownloadRequired(f"[{cfg.name}] MANUAL DOWNLOAD REQUIRED\n{cfg.manual_instructions}\n"
                                     f"Licence: {cfg.licence}\nTarget directory: {root}")
    if dry_run:
        logger.info("[%s] DRY RUN: would fetch %s (max_samples=%s) into %s", cfg.name,
                    cfg.hf_repo or cfg.download_url, cap, root)
        return "dry_run"
    logger.info("[%s] Licence: %s (%s)", cfg.name, cfg.licence, cfg.licence_url)

    if cfg.download_method == "url":
        if is_present(cfg, root):
            return "already_present"
        archive = project_root / "datasets" / ".archives" / f"{cfg.name}.zip"
        if not archive.exists():
            digest = fetch(cfg.download_url, archive)
        else:
            with archive.open("rb") as fh:
                digest = hashlib.file_digest(fh, "sha256").hexdigest()
        extract_zip(archive, root)
        if not is_present(cfg, root):
            raise DownloadError(f"[{cfg.name}] The archive does not have the expected layout.")
        archive.unlink()
        # An archive has no version number; its digest identifies the release.
        record_provenance(root.parent, cfg, version=f"sha256:{digest}", max_samples=None)
        return "downloaded"

    before = read_json(root / STATE_FILE)
    if not before and root.exists() and any(root.iterdir()):
        if is_present(cfg, root):
            return "already_present"  # placed there by the user
        raise DownloadError(f"[{cfg.name}] {root} holds files Doxis did not write (an older Hugging Face "
                            "cache?). Move them away and retry.")
    state = download_hf(cfg, root, cap, splits or cfg.hf_splits or ["test"], **hf_hooks)
    if state == before:
        return "already_present"
    record_provenance(root.parent, cfg, version=state["revision"], max_samples=cap, splits=state["splits"])
    return "downloaded"
