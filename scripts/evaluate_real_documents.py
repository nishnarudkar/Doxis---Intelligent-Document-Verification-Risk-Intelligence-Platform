#!/usr/bin/env python
"""Evaluate Doxis on your own real documents (scans and photos), labelled by hand.

    python scripts/evaluate_real_documents.py --draft      # pre-fill labels.json for new documents
    (correct each entry against the paper document and set "reviewed": true)
    python scripts/evaluate_real_documents.py              # score the reviewed documents
    python scripts/evaluate_real_documents.py --use-llm    # the same with the local model

Documents and labels stay in real_documents/ (ignored by git). Reports go to reports/real/:
the Markdown summary shows no document values; the JSON details do, so keep them local.
See real_documents/README.md for how to label.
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

from modules.integration.analysis import analyze_document
from public_datasets.evaluation.predictors import PredictorUnavailable, check_ocr, check_ollama
from public_datasets.evaluation.real_documents import LabelError, evaluate, to_markdown
from public_datasets.evaluation.report_generator import write_files

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    parser.add_argument("--root", type=Path, default=_PROJECT_ROOT / "real_documents")
    parser.add_argument("--draft", action="store_true", help="Pre-fill labels for documents without a label.")
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--output-dir", type=Path, default=_PROJECT_ROOT / "reports" / "real")
    args = parser.parse_args(argv)
    try:
        ocr = check_ocr()
        if args.use_llm:
            check_ollama()
    except PredictorUnavailable as exc:
        logger.error("%s", exc)
        return 1
    options = {"model": args.model} if args.model else {}

    def analyse(content: bytes, name: str, today: date):
        return analyze_document(content, name, ocr=ocr, use_llm=args.use_llm, today=today, **options).report

    start = time.monotonic()
    try:
        result = evaluate(args.root, analyse, draft=args.draft, progress=logger.info)
    except LabelError as exc:
        logger.error("%s", exc)
        return 1
    for name, error in result["errors"].items():
        logger.warning("%s could not be processed: %s", name, error)
    if args.draft:
        print(f"Drafted {len(result['drafted'])} new entries in {args.root / 'labels.json'}; "
              f"{len(result['unreviewed'])} entries still need review.")
        return 0
    result["use_llm"] = args.use_llm
    result["elapsed_seconds"] = round(time.monotonic() - start, 2)
    paths = write_files({"json": json.dumps(result, indent=2, ensure_ascii=False), "md": to_markdown(result)},
                        args.output_dir, "real_documents")
    print(f"Scored {result['summary']['documents']} reviewed documents "
          f"({len(result['unreviewed'])} not reviewed, {len(result['unlabelled_files'])} without a label).")
    for path in paths.values():
        print(f"    {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
