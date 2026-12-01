#!/usr/bin/env python
"""Evaluate Doxis on the verification team's 300 synthetic invoices.

    python scripts/evaluate_invoice_benchmark.py --root path/containing/data
    python scripts/evaluate_invoice_benchmark.py --root . --limit-per-category 5 --text-source ocr
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import date
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from public_datasets.evaluation.invoice_benchmark import evaluate_invoices, to_markdown
from public_datasets.evaluation.predictors import PredictorUnavailable, check_ocr, check_ollama
from public_datasets.evaluation.report_generator import write_files
from public_datasets.evaluation.synthetic_benchmark import BenchmarkError

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    parser.add_argument("--root", type=Path, default=_PROJECT_ROOT, help="Directory that contains data/ground_truth.json")
    parser.add_argument("--text-source", choices=("text_layer", "ocr"), default="text_layer")
    parser.add_argument("--reference-date", type=date.fromisoformat, default=date(2026, 12, 1),
                        help="Date the benchmark is evaluated at (default: 2026-12-01, its generation date).")
    parser.add_argument("--limit-per-category", type=int)
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=_PROJECT_ROOT / "reports" / "synthetic_invoices")
    args = parser.parse_args(argv)
    start = time.monotonic()
    try:
        if args.use_llm:
            check_ollama()
        report = evaluate_invoices(
            args.root, reference_date=args.reference_date, text_source=args.text_source, use_llm=args.use_llm,
            ocr=check_ocr() if args.text_source == "ocr" else None, limit_per_category=args.limit_per_category)
    except (BenchmarkError, PredictorUnavailable) as exc:
        logger.error("%s", exc)
        return 1
    report["elapsed_seconds"] = round(time.monotonic() - start, 2)
    paths = write_files({"json": json.dumps(report, indent=2, ensure_ascii=False), "md": to_markdown(report)},
                        args.output_dir, "synthetic_invoices")
    print(to_markdown(report))
    for path in paths.values():
        print(f"    {path}")
    return 0 if report["evaluated_samples"] else 1


if __name__ == "__main__":
    sys.exit(main())
