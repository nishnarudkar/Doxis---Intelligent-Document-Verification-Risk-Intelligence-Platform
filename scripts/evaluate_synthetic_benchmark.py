#!/usr/bin/env python
"""Evaluate Doxis on the synthetic benchmark (separate from public datasets).

    python scripts/evaluate_synthetic_benchmark.py
    python scripts/evaluate_synthetic_benchmark.py --root path/to/doxis_benchmark_v1
    python scripts/evaluate_synthetic_benchmark.py --text-source ocr --use-llm
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from public_datasets.evaluation.predictors import PredictorUnavailable, check_ocr, check_ollama
from public_datasets.evaluation.report_generator import write_files
from public_datasets.evaluation.synthetic_benchmark import (
    TEXT_SOURCES, BenchmarkError, evaluate_benchmark, to_csv, to_markdown,
)

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    parser.add_argument("--root", type=Path, default=_PROJECT_ROOT / "sample_documents")
    parser.add_argument("--text-source", choices=TEXT_SOURCES, default="pdf-text-layer",
                        help="pdf-text-layer needs no OCR engine but does not test OCR.")
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--no-paddle", action="store_true", help="Use Tesseract only.")
    parser.add_argument("--output-dir", type=Path, default=_PROJECT_ROOT / "reports" / "synthetic")
    args = parser.parse_args(argv)
    start = time.monotonic()
    try:
        ocr = check_ocr(use_paddle=not args.no_paddle) if args.text_source == "ocr" else None
        if args.use_llm:
            check_ollama()
        report = evaluate_benchmark(args.root, text_source=args.text_source, use_llm=args.use_llm,
                                    model=args.model, ocr=ocr)
    except (BenchmarkError, PredictorUnavailable) as exc:
        logger.error("%s", exc)
        return 1
    report["elapsed_seconds"] = round(time.monotonic() - start, 2)
    paths = write_files({"json": json.dumps(report, indent=2, ensure_ascii=False), "csv": to_csv(report),
                         "md": to_markdown(report)}, args.output_dir, "synthetic")
    print(f"synthetic: evaluated {report['evaluated_samples']} of {report['total_samples']}")
    for path in paths.values():
        print(f"    {path}")
    return 0 if report["evaluated_samples"] else 1


if __name__ == "__main__":
    sys.exit(main())
