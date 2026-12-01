#!/usr/bin/env python
"""Download public datasets for Doxis evaluation.

Usage
-----
List available datasets:
    python scripts/download_public_datasets.py --list

Download a specific dataset:
    python scripts/download_public_datasets.py --datasets funsd

Download multiple datasets:
    python scripts/download_public_datasets.py --datasets sroie cord

Download with a sample cap (useful for large datasets like rvl_cdip):
    python scripts/download_public_datasets.py --datasets rvl_cdip --max-samples 200

Dry run (show what would happen):
    python scripts/download_public_datasets.py --datasets funsd --dry-run

Design rules:
- No dataset is downloaded unless explicitly named on the command line.
- Downloaded files are stored in datasets/ (git-ignored).
- Duplicate downloads are skipped (presence check on the local directory).
- Manual-download datasets print instructions and exit without attempting a download.
- HuggingFace datasets are downloaded via the ``datasets`` library when available.
- Direct URL downloads use stdlib urllib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

# Project root is two levels up from this script
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from public_datasets.config import load_dataset_configs, DatasetConfig

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

_DATASETS_ROOT = _PROJECT_ROOT / "datasets"
_REGISTRY_FILE = _DATASETS_ROOT / ".download_registry.json"


# ---------------------------------------------------------------------------
# Registry (tracks what was downloaded)
# ---------------------------------------------------------------------------

def _load_registry() -> dict:
    if _REGISTRY_FILE.exists():
        try:
            return json.loads(_REGISTRY_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_registry(registry: dict) -> None:
    _DATASETS_ROOT.mkdir(parents=True, exist_ok=True)
    _REGISTRY_FILE.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def _register(registry: dict, name: str, info: dict) -> None:
    registry[name] = {**info, "downloaded_at": datetime.now(timezone.utc).isoformat()}
    _save_registry(registry)


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def _download_url(url: str, dest: Path, dry_run: bool = False) -> None:
    if dry_run:
        logger.info("[DRY RUN] Would download %s → %s", url, dest)
        return
    logger.info("Downloading %s ...", url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(url, dest)  # noqa: S310 (URL is from our config, not user input)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Download failed: {exc}") from exc
    logger.info("Saved to %s (%d bytes)", dest, dest.stat().st_size)


def _extract_zip(zip_path: Path, extract_to: Path, dry_run: bool = False) -> None:
    if dry_run:
        logger.info("[DRY RUN] Would extract %s → %s", zip_path, extract_to)
        return
    logger.info("Extracting %s ...", zip_path)
    extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    logger.info("Extracted to %s", extract_to)


def _download_hf(hf_repo: str, local_dir: Path, max_samples: int | None,
                 dry_run: bool = False) -> None:
    if dry_run:
        logger.info("[DRY RUN] Would download HuggingFace dataset '%s' → %s", hf_repo, local_dir)
        return
    try:
        from datasets import load_dataset  # type: ignore[import]
    except ImportError:
        raise RuntimeError(
            "The 'datasets' library is not installed. "
            "Install it with: pip install datasets\n"
            "Then re-run this script."
        )
    logger.info("Downloading HuggingFace dataset '%s' (max_samples=%s) ...", hf_repo, max_samples)
    local_dir.mkdir(parents=True, exist_ok=True)
    kwargs: dict = {"path": hf_repo, "cache_dir": str(local_dir)}
    if max_samples:
        kwargs["split"] = f"train[:{max_samples}]+test[:{max_samples}]"
    ds = load_dataset(**kwargs)
    logger.info("Dataset cached at %s", local_dir)
    logger.info("Dataset info: %s", ds)


# ---------------------------------------------------------------------------
# Per-dataset download dispatch
# ---------------------------------------------------------------------------

def download_dataset(cfg: DatasetConfig, max_samples: int | None, dry_run: bool,
                     registry: dict) -> bool:
    """Download one dataset. Returns True on success."""
    local_dir = _PROJECT_ROOT / cfg.local_dir

    # Skip if already present
    if local_dir.exists() and any(local_dir.iterdir()):
        logger.info("[%s] Already downloaded at %s. Skipping.", cfg.name, local_dir)
        return True

    if cfg.access == "manual_download":
        logger.warning(
            "\n[%s] MANUAL DOWNLOAD REQUIRED\n%s\n"
            "Target directory: %s\n",
            cfg.name, cfg.manual_instructions or "See dataset source URL.",
            local_dir,
        )
        return False

    effective_max = max_samples if max_samples is not None else cfg.default_max_samples

    try:
        if cfg.download_method == "hf":
            _download_hf(cfg.hf_repo, local_dir, effective_max, dry_run)
        elif cfg.download_method == "url":
            zip_path = local_dir / "download.zip"
            _download_url(cfg.download_url, zip_path, dry_run)
            if not dry_run:
                _extract_zip(zip_path, local_dir, dry_run)
                zip_path.unlink(missing_ok=True)
        else:
            logger.error("[%s] Unknown download_method: %s", cfg.name, cfg.download_method)
            return False

        if not dry_run:
            _register(registry, cfg.name, {
                "source": cfg.source_url,
                "licence": cfg.licence,
                "max_samples": effective_max,
                "local_dir": str(local_dir),
            })
        logger.info("[%s] Done.", cfg.name)
        return True

    except Exception as exc:
        logger.error("[%s] Download failed: %s", cfg.name, exc)
        return False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download public datasets for Doxis evaluation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--list", action="store_true", help="List available datasets and exit.")
    parser.add_argument("--datasets", nargs="+", metavar="NAME",
                        help="Dataset names to download (space-separated).")
    parser.add_argument("--max-samples", type=int, default=None, metavar="N",
                        help="Maximum samples per dataset (overrides dataset default).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would happen without downloading anything.")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    all_configs = load_dataset_configs()

    if args.list:
        print("\nAvailable datasets:\n")
        print(f"  {'Name':<15} {'Access':<20} {'Default max':<15} Description")
        print(f"  {'-'*14} {'-'*19} {'-'*14} {'-'*40}")
        for cfg in all_configs:
            max_s = str(cfg.default_max_samples) if cfg.default_max_samples else "all"
            print(f"  {cfg.name:<15} {cfg.access:<20} {max_s:<15} {cfg.description[:60].strip()}")
        print()
        return

    if not args.datasets:
        parser.print_help()
        sys.exit(1)

    # Validate requested names
    config_map = {cfg.name: cfg for cfg in all_configs}
    unknown = [n for n in args.datasets if n not in config_map]
    if unknown:
        logger.error("Unknown dataset(s): %s. Use --list to see valid names.", ", ".join(unknown))
        sys.exit(1)

    registry = _load_registry()
    results: dict[str, bool] = {}
    for name in args.datasets:
        cfg = config_map[name]
        logger.info("\n=== Downloading: %s ===", name)
        results[name] = download_dataset(cfg, args.max_samples, args.dry_run, registry)

    print("\n--- Download summary ---")
    for name, ok in results.items():
        status = "OK" if ok else "FAILED/MANUAL"
        print(f"  {name}: {status}")

    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
