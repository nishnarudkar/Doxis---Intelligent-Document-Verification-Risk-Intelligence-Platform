#!/usr/bin/env python
"""Evaluate Doxis performance on public datasets.

Usage
-----
Evaluate all prepared datasets using mock predictions:
    python scripts/evaluate_public_datasets.py

Evaluate a specific dataset with the Doxis OCR pipeline:
    python scripts/evaluate_public_datasets.py --datasets funsd --use-doxis-pipeline

Evaluate with the LLM extraction step (requires local Ollama):
    python scripts/evaluate_public_datasets.py --datasets sroie --use-doxis-pipeline --use-llm

Custom output directory:
    python scripts/evaluate_public_datasets.py --output-dir reports/eval/

Configurable IoU threshold:
    python scripts/evaluate_public_datasets.py --iou-threshold 0.75

Random seed for reproducibility:
    python scripts/evaluate_public_datasets.py --seed 123
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from public_datasets.config import load_dataset_configs
from public_datasets.adapters.base_adapter import DatasetNotFoundError, AdapterError
from public_datasets.evaluation.evaluation_runner import evaluate_dataset
from public_datasets.evaluation.report_generator import write_reports

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

_DATASETS_ROOT = _PROJECT_ROOT / "datasets"
_DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "reports" / "public_datasets"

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


def run_evaluation(name: str, cfg, max_samples: int | None, output_dir: Path,
                   use_doxis_pipeline: bool, use_llm: bool,
                   iou_threshold: float, seed: int) -> dict:
    local_dir = _PROJECT_ROOT / cfg.local_dir
    adapter_path = _ADAPTER_MAP.get(name)
    if not adapter_path:
        logger.warning("[%s] No adapter registered; skipping.", name)
        return {"name": name, "status": "no_adapter"}

    AdapterClass = _import_adapter(adapter_path)
    effective_max = max_samples if max_samples is not None else cfg.default_max_samples

    try:
        adapter = AdapterClass(dataset_root=local_dir, max_samples=effective_max)
        samples = adapter.load_samples()
    except DatasetNotFoundError as exc:
        logger.warning("[%s] Dataset not downloaded: %s", name, exc)
        return {"name": name, "status": "not_downloaded"}
    except AdapterError as exc:
        logger.error("[%s] Adapter error: %s", name, exc)
        return {"name": name, "status": "adapter_error"}

    if not samples:
        logger.warning("[%s] No samples loaded.", name)
        return {"name": name, "status": "no_samples"}

    logger.info("[%s] Evaluating %d samples ...", name, len(samples))
    result = evaluate_dataset(
        samples=samples,
        dataset_root=local_dir if use_doxis_pipeline else None,
        use_doxis_pipeline=use_doxis_pipeline,
        use_llm=use_llm,
        iou_threshold=iou_threshold,
        random_seed=seed,
    )

    written = write_reports(result, output_dir / name)
    logger.info("[%s] Reports written:", name)
    for fmt, path in written.items():
        logger.info("  %s: %s", fmt, path)

    return {
        "name": name,
        "status": "ok",
        "samples": len(samples),
        "reports": {k: str(v) for k, v in written.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Doxis on public datasets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--datasets", nargs="+", metavar="NAME",
                        help="Dataset names to evaluate (default: all downloaded).")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Max samples per dataset.")
    parser.add_argument("--output-dir", type=Path, default=_DEFAULT_OUTPUT_DIR,
                        help=f"Report output directory (default: {_DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--use-doxis-pipeline", action="store_true",
                        help="Run the Doxis OCR+extraction pipeline on each sample image.")
    parser.add_argument("--use-llm", action="store_true",
                        help="Enable Ollama LLM extraction (requires local Ollama).")
    parser.add_argument("--iou-threshold", type=float, default=0.5,
                        help="IoU threshold for bounding-box metrics (default: 0.5).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed recorded in reports (default: 42).")
    args = parser.parse_args()

    all_configs = load_dataset_configs()
    if not all_configs:
        logger.error("No dataset configurations found.")
        sys.exit(1)

    config_map = {cfg.name: cfg for cfg in all_configs}

    if args.datasets:
        unknown = [n for n in args.datasets if n not in config_map]
        if unknown:
            logger.error("Unknown dataset(s): %s", ", ".join(unknown))
            sys.exit(1)
        names = args.datasets
    else:
        names = [
            name for name, cfg in config_map.items()
            if (_PROJECT_ROOT / cfg.local_dir).exists()
        ]
        if not names:
            logger.info("No downloaded datasets found. Run download_public_datasets.py first.")
            sys.exit(0)

    results = {}
    for name in names:
        logger.info("\n=== Evaluating: %s ===", name)
        results[name] = run_evaluation(
            name=name,
            cfg=config_map[name],
            max_samples=args.max_samples,
            output_dir=args.output_dir,
            use_doxis_pipeline=args.use_doxis_pipeline,
            use_llm=args.use_llm,
            iou_threshold=args.iou_threshold,
            seed=args.seed,
        )

    print("\n--- Evaluation summary ---")
    for name, info in results.items():
        status = info.get("status", "unknown")
        count = info.get("samples", 0)
        print(f"  {name}: {status} ({count} samples)")
        if "reports" in info:
            for fmt, path in info["reports"].items():
                print(f"    {fmt}: {path}")


if __name__ == "__main__":
    main()
