"""Real-document evaluation: drafting labels, validation and scoring (fake OCR, no model)."""

from __future__ import annotations

import json
import subprocess
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pytest

from modules.document_intelligence.ocr import OCRResult
from modules.integration.analysis import analyze_document
from public_datasets.evaluation.real_documents import LabelError, evaluate, to_markdown

PNG = cv2.imencode(".png", np.full((400, 400, 3), 255, np.uint8))[1].tobytes()
TEXT = {
    # 100 + 18 != 120: a real inconsistency
    "bad_total.png": ["INVOICE", "Invoice No: INV-7", "Invoice Date: 03/11/2026", "Bill To: Asha Rao",
                      "Subtotal: 100.00", "Tax: 18.00", "Total: 120.00"],
    "clean.png": ["INVOICE", "Invoice No: INV-8", "Invoice Date: 04/11/2026", "Bill To: Ravi Shah",
                  "Subtotal: 100.00", "Tax: 18.00", "Total: 118.00"],
}


class FakeOCR:
    def __init__(self):
        self.name = None

    def extract(self, image):
        lines = TEXT[self.name]
        blocks = [{"text": t, "confidence": .9, "bbox": {"x1": 10, "y1": 30 * i, "x2": 380, "y2": 30 * i + 20}}
                  for i, t in enumerate(lines)]
        return OCRResult("\n".join(lines), blocks, "paddleocr", [])


def analyse(content, name, today):
    ocr = FakeOCR(); ocr.name = Path(name).name
    return analyze_document(content, name, ocr=ocr, use_llm=False, today=today).report


@pytest.fixture
def root(tmp_path):
    for name in TEXT:
        (tmp_path / name).write_bytes(PNG)
    (tmp_path / "notes.txt").write_text("not a document")
    return tmp_path


def labels(root):
    return json.loads((root / "labels.json").read_text(encoding="utf-8"))


def save(root, data):
    (root / "labels.json").write_text(json.dumps(data), encoding="utf-8")


def test_draft_prefills_new_documents_only(root):
    result = evaluate(root, analyse, draft=True)
    assert result["drafted"] == ["bad_total.png", "clean.png"] and not result["errors"]
    data = labels(root)
    date.fromisoformat(data["reference_date"])
    entry = data["documents"][0]
    assert entry["reviewed"] is False and entry["has_problem"] is None and entry["document_type"] == "invoice"
    assert entry["fields"]["invoice_number"] == "INV-7"
    assert "discount_amount" in entry["fields"] and entry["fields"]["discount_amount"] is None  # to fill in
    assert set(entry["elements"]) == {"qr", "barcode", "stamp", "signature"}

    entry["fields"]["invoice_number"] = "edited"
    save(root, data)
    (root / "sub").mkdir(); (root / "sub" / "clean.png").write_bytes(PNG)
    again = evaluate(root, analyse, draft=True)
    assert again["drafted"] == ["sub/clean.png"]
    assert labels(root)["documents"][0]["fields"]["invoice_number"] == "edited"  # edits are kept


def reviewed(root):
    evaluate(root, analyse, draft=True)
    data = labels(root)
    data["reference_date"] = "2026-12-01"
    bad, clean = data["documents"]
    bad.update(reviewed=True, has_problem=True,
               fields={"invoice_number": "INV-7", "invoice_date": "3 November 2026", "recipient_name": "Asha Rao",
                       "total_amount": "120", "issuer_name": "Kulkarni Traders"},
               absent_fields=["subtotal_amount"], elements={"qr": False, "stamp": True, "signature": None})
    clean.update(reviewed=True, has_problem=False,
                 fields={"invoice_number": "INV-9", "invoice_date": "04/11/2026", "total_amount": "118.00"},
                 absent_fields=[], elements={"qr": False})
    save(root, data)
    return evaluate(root, analyse)


def test_scoring(root):
    result = reviewed(root)
    bad, clean = result["documents"]
    assert bad["fields"]["correct"] == ["invoice_number", "invoice_date", "recipient_name", "total_amount"]
    assert bad["fields"]["missed"] == ["issuer_name"] and bad["fields"]["spurious"] == ["subtotal_amount"]
    assert bad["elements"] == {"qr": "tn", "stamp": "fn"}  # null is not scored
    assert bad["problem"] == "tp" and "arithmetic_mismatch" in bad["inconsistencies"]
    assert clean["fields"]["wrong"] == ["invoice_number"] and clean["problem"] == "tn"
    assert clean["values"]["invoice_number"] == {"labelled": "INV-9", "predicted": "INV-8"}
    assert "discount_amount" in clean["unlabelled_fields"] or "tax_amount" in clean["unlabelled_fields"]

    s = result["summary"]
    assert s["documents"] == 2 and s["document_type_accuracy"] == 1.0
    assert (s["fields"]["correct"], s["fields"]["wrong"], s["fields"]["missed"], s["fields"]["labelled"]) == (6, 1, 1, 8)
    assert s["problems"]["recall"] == 1.0 and s["problems"]["false_positive_rate"] == 0.0
    assert s["elements"]["stamp"]["recall"] == 0.0 and s["per_field"]["invoice.issuer_name"] == {"missed": 1}


def test_summary_shows_no_document_values(root):
    text = to_markdown(reviewed(root))
    assert "Fields correct" in text and "bad_total.png" in text and "issuer_name (missed)" in text
    for value in ("INV-7", "INV-8", "INV-9", "Asha", "Kulkarni", "120.00"):
        assert value not in text


def test_unreviewed_and_unlabelled_files_are_listed_not_scored(root):
    evaluate(root, analyse, draft=True)
    (root / "new.png").write_bytes(PNG)
    result = evaluate(root, analyse)
    assert result["summary"]["documents"] == 0 and result["unreviewed"] == ["bad_total.png", "clean.png"]
    assert result["unlabelled_files"] == ["new.png"]
    assert "Nothing to score yet" in to_markdown(result)


@pytest.mark.parametrize("change,message", [
    ({"fields": {"invoice_number": None}}, "fill in"),
    ({"fields": {"total_amount": "1"}, "absent_fields": ["total_amount"]}, "both"),
    ({"document_type": "passport"}, "document_type"),
    ({"elements": {"hologram": True}}, "elements"),
    ({"has_problem": "maybe"}, "has_problem"),
    ({"typo_key": 1}, "unknown keys"),
])
def test_invalid_reviewed_labels_are_rejected(root, change, message):
    evaluate(root, analyse, draft=True)
    data = labels(root)
    data["documents"][0].update(reviewed=True, has_problem=False, fields={"invoice_number": "INV-7"},
                                absent_fields=[], elements={})
    data["documents"][0].update(change)
    save(root, data)
    with pytest.raises(LabelError, match=message):
        evaluate(root, analyse)


def test_missing_folder_and_broken_json(tmp_path):
    with pytest.raises(LabelError, match="does not exist"):
        evaluate(tmp_path / "nope", analyse)
    (tmp_path / "labels.json").write_text("{broken")
    with pytest.raises(LabelError, match="not valid JSON"):
        evaluate(tmp_path, analyse)


def test_unreadable_file_is_reported_not_fatal(root):
    (root / "broken.png").write_bytes(b"not an image")
    result = evaluate(root, analyse, draft=True)
    assert "broken.png" in result["errors"] and "clean.png" in result["drafted"]


def test_real_documents_are_ignored_by_git():
    repo = Path(__file__).resolve().parents[1]
    check = lambda p: subprocess.run(["git", "check-ignore", "-q", p], cwd=repo).returncode == 0
    assert check("real_documents/invoice_01.jpg") and check("real_documents/labels.json")
    assert not check("real_documents/README.md")


@pytest.mark.parametrize("key,labelled,predicted,equal", [
    ("invoice_date", "3 November 2026", "03/11/2026", True),
    ("invoice_date", "4 November 2026", "03/11/2026", False),
    ("total_amount", "Rs. 1,180", "1180.00", True),
    ("total_amount", "1,180.00", "1,118.00", False),
    ("invoice_number", "INV-7", " inv-7 ", True),     # text: case and outer spaces do not matter
    ("invoice_number", "INV-7", "INV-1", False),
    ("total_amount", "see page 2", "see page 2", True),  # not a number: compared as text
])
def test_values_compare_by_field_kind(key, labelled, predicted, equal):
    from public_datasets.evaluation.real_documents import same
    assert same("invoice", key, labelled, predicted) is equal
