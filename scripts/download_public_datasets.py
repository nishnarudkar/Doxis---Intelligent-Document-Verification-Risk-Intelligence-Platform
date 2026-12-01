#!/usr/bin/env python
"""Download public datasets for Doxis evaluation (explicit opt-in only).

    python scripts/download_public_datasets.py --list
    python scripts/download_public_datasets.py --datasets funsd
    python scripts/download_public_datasets.py --datasets sroie cord --max-samples 50
    python scripts/download_public_datasets.py --datasets rvl_cdip --max-samples 200
    python scripts/download_public_datasets.py --datasets funsd --dry-run

Re-running a command resumes an interrupted download and skips finished ones.
Exit codes: 0 success, 1 failure, 2 usage error, 3 manual download required.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from public_datasets.config import ConfigError, load_dataset_configs
from public_datasets.download import DownloadError, ManualDownloadRequired, download_dataset

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    parser.add_argument("--list", action="store_true", help="List available datasets and exit.")
    parser.add_argument("--datasets", nargs="+", metavar="NAME", help="Datasets to download.")
    parser.add_argument("--max-samples", type=int, metavar="N",
                        help="Maximum samples per dataset (Hugging Face datasets; overrides the default).")
    parser.add_argument("--splits", nargs="+", choices=["train", "validation", "test"],
                        help="Splits to fetch from Hugging Face datasets (default: see datasets.yaml).")
    parser.add_argument("--dry-run", action="store_true", help="Show what would happen without downloading.")
    args = parser.parse_args(argv)
    try:
        configs = {c.name: c for c in load_dataset_configs()}
    except ConfigError as exc:
        logger.error("%s", exc)
        return 1

    if args.list:
        for cfg in configs.values():
            print(f"{cfg.name:<10} {cfg.access:<16} default max: {cfg.default_max_samples or 'all'}\n"
                  f"           {cfg.description}\n           Licence: {cfg.licence}\n")
        return 0
    if not args.datasets:
        parser.error("name at least one dataset with --datasets (nothing is downloaded by default)")
    unknown = [n for n in args.datasets if n not in configs]
    if unknown:
        parser.error(f"unknown dataset(s): {', '.join(unknown)}; choose from {', '.join(configs)}")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be at least 1")

    results: dict[str, str] = {}
    for name in args.datasets:
        try:
            results[name] = download_dataset(configs[name], _PROJECT_ROOT, args.max_samples,
                                             args.splits, args.dry_run)
        except ManualDownloadRequired as exc:
            print(f"\n{exc}\n")
            results[name] = "manual"
        except DownloadError as exc:
            logger.error("[%s] %s", name, exc)
            results[name] = "failed"
        except KeyboardInterrupt:
            logger.warning("Interrupted. Run the same command again to resume.")
            return 1
    print("\n--- Download summary ---")
    for name, status in results.items():
        print(f"  {name}: {status}")
    return 1 if "failed" in results.values() else 3 if "manual" in results.values() else 0


if __name__ == "__main__":
    sys.exit(main())
