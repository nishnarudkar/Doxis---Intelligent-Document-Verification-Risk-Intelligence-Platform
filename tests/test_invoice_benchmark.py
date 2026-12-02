"""Evaluator for the verification team's synthetic invoices, on PDFs made at test time."""

from __future__ import annotations

import hashlib
import json
from datetime import date

import pymupdf
import pytest

from public_datasets.evaluation.invoice_benchmark import evaluate_invoices, to_markdown
from public_datasets.evaluation.synthetic_benchmark import BenchmarkError
from scripts import evaluate_invoice_benchmark

TODAY = date(2026, 12, 1)


@pytest.fixture
def root(tmp_path):
    cases = []
    for i, (category, printed, meta) in enumerate([("valid", "2026-01-02", False), ("field_inconsistencies", "2026-15-45", False),
                                                  ("metadata_anomalies", "2026-01-02", True)], start=1):
        pdf = pymupdf.open()
        pdf.new_page().insert_text((50, 60), f"TAX INVOICE\nInvoice ID: INV-{i}\nInvoice Date: {printed}\nCustomer: X\n"
                                             "GRAND TOTAL: INR 1,627.45")
        pdf.set_metadata({"creationDate": "D:20351231000000" if meta else "D:20261101000000"})
        content = pdf.tobytes()
        (tmp_path / f"{i}.pdf").write_bytes(content)
        fields = {"document_id": f"INV-{i}", "date": printed, "amount": 1627.45, "currency": "INR"}
        absent = {f"{e}_present": False for e in ("qr", "barcode", "stamp", "signature")}
        absent |= {"qr_readable": None, "barcode_readable": None, "stamp_clear": None, "signature_clear": None}
        cases.append({"document_id": f"INV-{i}", "category": category, "file": f"{i}.pdf", "printed_fields": fields,
                      "qr_fields": None, "barcode_expected_value": f"INV{i}",
                      "expected": {**absent, "metadata_anomaly": meta}, "sha256": hashlib.sha256(content).hexdigest()})
    (tmp_path / "data").mkdir()
    (tmp_path / "data/ground_truth.json").write_text(json.dumps(cases))
    return tmp_path


def test_conditions_fields_and_presence(root):
    r = evaluate_invoices(root, reference_date=TODAY)
    for name in ("invalid_date", "metadata_anomaly"):
        row = r["conditions"][name]
        assert (row["tp"], row["fp"], row["fn"], row["tn"]) == (1, 0, 0, 2), name
    assert r["conditions"]["qr_data_mismatch"]["tn"] == 3
    assert all(f["accuracy"] == 1 for f in r["fields"].values())
    assert "Review priority by category" in to_markdown(r)


def test_bad_files_are_skipped_with_reason(root):
    (root / "1.pdf").unlink()
    (root / "2.pdf").write_bytes(b"%PDF changed")
    assert evaluate_invoices(root, reference_date=TODAY)["skip_reasons"] == {"document_missing": 1, "hash_mismatch": 1}


def test_path_outside_root_is_not_read(root):
    gt = root / "data/ground_truth.json"
    cases = json.loads(gt.read_text())
    cases[0]["file"] = "../../x.pdf"
    gt.write_text(json.dumps(cases))
    assert evaluate_invoices(root, reference_date=TODAY)["skip_reasons"] == {"document_missing": 1}


def test_cli(root, tmp_path):
    assert evaluate_invoice_benchmark.main(["--root", str(root), "--output-dir", str(tmp_path / "o"),
                                            "--limit-per-category", "1"]) == 0
    assert evaluate_invoice_benchmark.main(["--root", str(tmp_path / "none"), "--output-dir", str(tmp_path / "o")]) == 1
    with pytest.raises(BenchmarkError):
        evaluate_invoices(tmp_path / "none", reference_date=TODAY)
