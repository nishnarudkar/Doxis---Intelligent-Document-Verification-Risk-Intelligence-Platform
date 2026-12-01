#!/usr/bin/env python
"""Evaluate Doxis on downloaded public datasets.

    # Pipeline self-test without any model
    python scripts/evaluate_public_datasets.py --datasets funsd --predictor echo

    # Real classifier on ground-truth text (no OCR engine needed)
    python scripts/evaluate_public_datasets.py --datasets funsd --predictor oracle-text

    # Real OCR (PaddleOCR, falling back to Tesseract), optionally with Ollama
    python scripts/evaluate_public_datasets.py --datasets funsd --predictor doxis --max-samples 20
    python scripts/evaluate_public_datasets.py --datasets sroie --predictor doxis --use-llm

The synthetic benchmark has its own command: scripts/evaluate_synthetic_benchmark.py.
Exit code 1 if any requested dataset could not be evaluated.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from public_datasets.adapters.base_adapter import AdapterError, DatasetNotFoundError
from public_datasets.adapters.registry import create_adapter
from public_datasets.config import ConfigError, DatasetConfig, load_dataset_configs
from public_datasets.download import REGISTRY_FILE, DownloadError, read_json
from public_datasets.evaluation.evaluation_runner import evaluate_dataset
from public_datasets.evaluation.predictors import (
    MOCK_PREDICTORS, PREDICTOR_NAMES, PredictorUnavailable, make_predictor,
)
from public_datasets.evaluation.report_generator import write_reports

logger = logging.getLogger(__name__)


def run_evaluation(cfg: DatasetConfig, root: Path, output_dir: Path, *, predictor: str = "none",
                   max_samples: int | None = None, split: str | None = None, use_llm: bool = False,
                   use_paddle: bool = True, use_gpu: bool = False, model: str | None = None,
                   iou_threshold: float = 0.5, ignore_case: bool = False, seed: int = 42) -> dict:
    cap = max_samples if max_samples is not None else cfg.default_max_samples
    adapter = create_adapter(cfg.name, root, max_samples=cap, split=split, seed=seed)
    try:
        samples = adapter.load_samples()
    except DatasetNotFoundError as exc:
        return {"status": "not_downloaded", "error": str(exc)}
    except AdapterError as exc:
        return {"status": "adapter_error", "error": str(exc)}
    try:
        predict = make_predictor(predictor, dataset_root=root, use_llm=use_llm, use_paddle=use_paddle,
                                 use_gpu=use_gpu, model=model, seed=seed)
    except PredictorUnavailable as exc:
        return {"status": "predictor_unavailable", "error": str(exc)}

    result = evaluate_dataset(
        samples, dataset_root=root, predict_fn=predict, dataset_name=cfg.name,
        use_llm=use_llm and predictor not in MOCK_PREDICTORS,
        use_doxis_pipeline=predictor == "doxis", iou_threshold=iou_threshold, random_seed=seed,
        field_aliases=cfg.field_aliases, ignore_case=ignore_case, load_skips=adapter.load_skips,
        # The current registry file wins over what was recorded at download time.
        provenance={**(read_json(root.parent / REGISTRY_FILE).get(cfg.name) or {}),
                    "source": cfg.source_url, "licence": cfg.licence, "local_dir": cfg.local_dir},
        extra_config={"predictor": predictor, "max_samples": cap, "split": split or "all",
                      "use_paddle": use_paddle, "use_gpu": use_gpu,
                      "dataset_config_sha256": hashlib.sha256(repr(cfg).encode()).hexdigest()})
    paths = write_reports(result, output_dir / cfg.name)
    status = "ok" if result.evaluated_samples else "nothing_evaluated"
    return {"status": status, "evaluated": result.evaluated_samples, "skipped": result.skip_reasons, "reports": paths}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    parser.add_argument("--datasets", nargs="+", metavar="NAME", help="Default: every downloaded dataset.")
    parser.add_argument("--predictor", choices=PREDICTOR_NAMES, default="none",
                        help="Where predictions come from (default: none = nothing is predicted).")
    parser.add_argument("--use-doxis-pipeline", action="store_true", help="Same as --predictor doxis.")
    parser.add_argument("--use-llm", action="store_true", help="Extract fields with the local Ollama model.")
    parser.add_argument("--model", help="Ollama model (default: config/settings.py).")
    parser.add_argument("--no-paddle", action="store_true", help="Use Tesseract only.")
    parser.add_argument("--gpu", action="store_true", help="Let PaddleOCR use the GPU.")
    parser.add_argument("--split", choices=["train", "validation", "test"], help="Default: all downloaded splits.")
    parser.add_argument("--max-samples", type=int, help="Random subset of this size per dataset.")
    parser.add_argument("--seed", type=int, default=42, help="Seed of the subset and noisy mock (default: 42).")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--ignore-case", action="store_true", help="Case-insensitive CER/WER.")
    parser.add_argument("--output-dir", type=Path, default=_PROJECT_ROOT / "reports" / "public_datasets")
    args = parser.parse_args(argv)
    if args.use_doxis_pipeline:
        if args.predictor not in ("none", "doxis"):
            parser.error("--use-doxis-pipeline conflicts with --predictor")
        args.predictor = "doxis"
    if args.use_llm and args.predictor in MOCK_PREDICTORS:
        parser.error("--use-llm needs --predictor doxis or oracle-text")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be at least 1")
    if not 0 < args.iou_threshold <= 1:
        parser.error("--iou-threshold must be in (0, 1]")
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
            info = run_evaluation(configs[name], _PROJECT_ROOT / configs[name].local_dir, args.output_dir,
                                  predictor=args.predictor, max_samples=args.max_samples, split=args.split,
                                  use_llm=args.use_llm, use_paddle=not args.no_paddle, use_gpu=args.gpu,
                                  model=args.model, iou_threshold=args.iou_threshold,
                                  ignore_case=args.ignore_case, seed=args.seed)
        except DownloadError as exc:
            info = {"status": "error", "error": str(exc)}
        print(f"{name}: {info['status']} (evaluated {info.get('evaluated', 0)}, "
              f"skipped {info.get('skipped') or 'none'}) {info.get('error', '')}")
        for path in info.get("reports", {}).values():
            print(f"    {path}")
        failed |= info["status"] != "ok"
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
