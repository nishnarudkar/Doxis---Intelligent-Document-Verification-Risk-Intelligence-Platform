#!/usr/bin/env python
"""Prepare (validate and index) downloaded public datasets.

Run this after download_public_datasets.py to verify that the downloaded
data matches the expected structure and to build a sample index JSON for
fast loading during evaluation.

Usage
-----
Prepare all downloaded datasets:
    python scripts/prepare_public_datasets.py

Prepare a specific dataset:
    python scripts/prepare_public_datasets.py --datasets funsd

Options:
    --max-samples N   Cap the number of samples to index (useful during dev)
    --output-dir DIR  Where to write index files (default: datasets/.index/)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from public_datasets.config import load_dataset_configs, DatasetConfig
from public_datasets.adapters.base_adapter import DatasetNotFoundError, AdapterError

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

_DATASETS_ROOT = _PROJECT_ROOT / "datasets"
_DEFAULT_INDEX_DIR = _DATASETS_ROOT / ".index"

_ADAPTER_MAP = {
    "funsd": "public_datasets.adapters.funsd_adapter.FUNSDAdapter",
    "sroie": "public_datasets.adapters.sroie_adapter.SROIEAdapter",
    "cord": "public_datasets.adapters.cord_adapter.CORDAdapter",
    "midv500": "public_datasets.adapters.midv500_adapter.MIDV500Adapter",
    "ephoie": "public_datasets.adapters.ephoie_adapter.EPHOIEAdapter",
    "rvl_cdip": "public_datasets.adapters.rvl_cdip_adapter.RVLCDIPAdapter",
}


def _import_adapter(dotted: str):
    module_path, class_name = dotted.rsplit(".", 1)
    import importlib
    mod = importlib.import_module(module_path)
    return getattr(mod, class_name)


def prepare_dataset(cfg: DatasetConfig, max_samples: int | None,
                    index_dir: Path) -> dict:
    local_dir = _PROJECT_ROOT / cfg.local_dir

    adapter_path = _ADAPTER_MAP.get(cfg.name)
    if not adapter_path:
        logger.warning("[%s] No adapter registered; skipping.", cfg.name)
        return {"name": cfg.name, "status": "no_adapter"}

    AdapterClass = _import_adapter(adapter_path)
    effective_max = max_samples if max_samples is not None else cfg.default_max_samples

    try:
        adapter = AdapterClass(dataset_root=local_dir, max_samples=effective_max)
        samples = adapter.load_samples()
    except DatasetNotFoundError as exc:
        logger.warning("[%s] Dataset not downloaded: %s", cfg.name, exc)
        return {"name": cfg.name, "status": "not_downloaded", "error": str(exc)}
    except AdapterError as exc:
        logger.error("[%s] Adapter error: %s", cfg.name, exc)
        return {"name": cfg.name, "status": "adapter_error", "error": str(exc)}

    # Build index
    index = {
        "name": cfg.name,
        "status": "ok",
        "sample_count": len(samples),
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "local_dir": str(local_dir),
        "max_samples": effective_max,
        "sample_ids": [s.sample_id for s in samples],
        "splits": list({s.split.value for s in samples}),
        "has_ocr_gt": sum(1 for s in samples if s.has_ocr_ground_truth()),
        "has_field_gt": sum(1 for s in samples if s.has_field_ground_truth()),
        "has_classification_gt": sum(1 for s in samples if s.has_classification_ground_truth()),
        "has_bbox_gt": sum(1 for s in samples if s.bounding_boxes),
    }

    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / f"{cfg.name}.json"
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    logger.info("[%s] Indexed %d samples → %s", cfg.name, len(samples), index_path)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare downloaded public datasets for evaluation.")
    parser.add_argument("--datasets", nargs="+", metavar="NAME",
                        help="Dataset names to prepare (default: all downloaded).")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=_DEFAULT_INDEX_DIR,
                        help=f"Index output directory (default: {_DEFAULT_INDEX_DIR})")
    args = parser.parse_args()

    all_configs = load_dataset_configs()
    if not all_configs:
        logger.error("No dataset configurations found. Check public_datasets/config/datasets.yaml.")
        sys.exit(1)

    config_map = {cfg.name: cfg for cfg in all_configs}

    if args.datasets:
        unknown = [n for n in args.datasets if n not in config_map]
        if unknown:
            logger.error("Unknown dataset(s): %s", ", ".join(unknown))
            sys.exit(1)
        selected = [config_map[n] for n in args.datasets]
    else:
        # Only attempt datasets whose local directory exists
        selected = [
            cfg for cfg in all_configs
            if (_PROJECT_ROOT / cfg.local_dir).exists()
        ]
        if not selected:
            logger.info("No downloaded datasets found under %s. Run download_public_datasets.py first.", _DATASETS_ROOT)
            sys.exit(0)

    results = {}
    for cfg in selected:
        logger.info("\n=== Preparing: %s ===", cfg.name)
        results[cfg.name] = prepare_dataset(cfg, args.max_samples, args.output_dir)

    print("\n--- Preparation summary ---")
    for name, info in results.items():
        status = info.get("status", "unknown")
        count = info.get("sample_count", 0)
        print(f"  {name}: {status} ({count} samples)")


if __name__ == "__main__":
    main()
