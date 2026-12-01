#!/usr/bin/env python
"""Validate downloaded datasets and write one index file per dataset.

    python scripts/prepare_public_datasets.py
    python scripts/prepare_public_datasets.py --datasets funsd --max-samples 50

The index (datasets/.index/<name>.json) records what ground truth exists, what had to
be skipped and where the data came from. Exit code 1 if a dataset cannot be prepared.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from public_datasets.adapters.base_adapter import AdapterError, DatasetNotFoundError
from public_datasets.adapters.registry import create_adapter
from public_datasets.config import ConfigError, DatasetConfig, load_dataset_configs
from public_datasets.download import REGISTRY_FILE, DownloadError, read_json, write_json

logger = logging.getLogger(__name__)


def prepare_dataset(cfg: DatasetConfig, root: Path, index_dir: Path,
                    max_samples: int | None = None, seed: int | None = None) -> dict:
    cap = max_samples if max_samples is not None else cfg.default_max_samples
    adapter = create_adapter(cfg.name, root, max_samples=cap, seed=seed)
    try:
        samples = adapter.load_samples()
    except DatasetNotFoundError as exc:
        return {"name": cfg.name, "status": "not_downloaded", "error": str(exc)}
    except AdapterError as exc:
        return {"name": cfg.name, "status": "adapter_error", "error": str(exc)}
    if not samples:
        return {"name": cfg.name, "status": "empty", "load_skips": adapter.load_skips,
                "error": f"No readable samples in {root}"}
    index = {
        "name": cfg.name, "status": "ok", "sample_count": len(samples),
        "prepared_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "local_dir": cfg.local_dir, "max_samples": cap, "seed": seed, "licence": cfg.licence,
        "source": cfg.source_url, "download": read_json(root.parent / REGISTRY_FILE).get(cfg.name),
        "splits": dict(sorted(Counter(s.split.value for s in samples).items())),
        "has_image": sum(bool(s.source_image_path) for s in samples),
        "has_ocr_gt": sum(s.has_ocr_ground_truth() for s in samples),
        "has_field_gt": sum(s.has_field_ground_truth() for s in samples),
        "has_classification_gt": sum(s.has_classification_ground_truth() for s in samples),
        "has_bbox_gt": sum(bool(s.bounding_boxes) for s in samples),
        "load_skips": adapter.load_skips,
        "sample_ids": [s.sample_id for s in samples],
    }
    write_json(index_dir / f"{cfg.name}.json", index)
    return index


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    parser.add_argument("--datasets", nargs="+", metavar="NAME", help="Default: every downloaded dataset.")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--seed", type=int, default=42, help="Seed of the random subset (default: 42).")
    parser.add_argument("--output-dir", type=Path, default=_PROJECT_ROOT / "datasets" / ".index")
    args = parser.parse_args(argv)
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be at least 1")
    try:
        configs = {c.name: c for c in load_dataset_configs()}
    except ConfigError as exc:
        logger.error("%s", exc)
        return 1
    unknown = [n for n in args.datasets or [] if n not in configs]
    if unknown:
        parser.error(f"unknown dataset(s): {', '.join(unknown)}; choose from {', '.join(configs)}")
    names = args.datasets or [n for n, c in configs.items() if (_PROJECT_ROOT / c.local_dir).exists()]
    if not names:
        print("No downloaded datasets found. Run download_public_datasets.py first.")
        return 0
    failed = False
    for name in names:
        try:
            info = prepare_dataset(configs[name], _PROJECT_ROOT / configs[name].local_dir, args.output_dir,
                                   args.max_samples, args.seed)
        except DownloadError as exc:
            info = {"status": "error", "error": str(exc)}
        print(f"{name}: {info['status']} ({info.get('sample_count', 0)} samples) {info.get('error', '')}")
        failed |= info["status"] != "ok"
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
