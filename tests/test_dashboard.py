"""Dashboard tests with Streamlit's AppTest (no browser, OCR engine or model)."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import app
from modules.integration import reviews

LINES = ["IDENTITY CARD", "Document ID: D-1", "Full Name: ![x](http://evil.invalid/a.png)", "Date of Birth: 2000-01-01",
         "Issue Date: 2014-01-01", "Expiry Date: 2024-01-01"]


def page():
    """Runs inside AppTest."""
    import datetime

    import app
    from modules.document_intelligence.ocr import OCRResult
    from modules.integration.analysis import analyze_document
    import streamlit as st

    class FakeOCR:
        def extract(self, image):
            lines = st.session_state["lines"]
            blocks = [{"text": t, "confidence": .5 if i == 1 else .9,
                       "bbox": {"x1": 0, "y1": 30 * i, "x2": 200, "y2": 30 * i + 20}} for i, t in enumerate(lines)]
            return OCRResult("\n".join(lines), blocks, "paddleocr", [])
    app.show(analyze_document(st.session_state["content"], "doc.png", ocr=FakeOCR(), use_llm=False,
                              today=datetime.date(2026, 12, 1)))


CONTENT = cv2.imencode(".png", np.full((300, 300, 3), 255, dtype=np.uint8))[1].tobytes()


def run(lines):
    at = AppTest.from_function(page, default_timeout=60)
    at.session_state["lines"] = lines
    at.session_state["content"] = CONTENT
    at.run()
    assert not at.exception
    return at


@pytest.fixture(autouse=True)
def local_reviews(tmp_path, monkeypatch):
    monkeypatch.setattr(reviews, "REPORTS_DIR", tmp_path)
    return tmp_path


def everything(at):
    kinds = ("markdown", "text", "caption", "info", "warning", "error", "success", "title", "subheader")
    return " ".join(str(e.value) for k in kinds for e in getattr(at, k))


def test_document_views():
    at = run(LINES)
    assert [t.label for t in at.tabs] == ["Findings", "Review priority", "Fields", "Text", "Preview", "Human review"]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Document type"] == "Identity document" and metrics["Review priority"] == "30/100"
    assert metrics["OCR confidence"].endswith("%")
    text = everything(at)
    assert "expired on 2024-01-01" in text and "Review recommended" in text
    assert "What to do" in text and "1. Investigate: Expiry date (page 1) - confirm whether an expired document" in text
    frames = [f.value.to_string() for f in at.dataframe]
    assert any("Document expired" in f for f in frames)         # risk contribution
    assert any("Document ID: D-1" in f for f in frames)         # low-confidence text / evidence


def test_document_text_is_never_rendered_as_markdown():
    at = run(LINES)
    assert not any("evil.invalid" in m.value for m in at.markdown)
    assert any("evil.invalid" in f.value.to_string() for f in at.dataframe)


def test_clean_document_is_not_called_authentic():
    at = run([*LINES[:2], "Full Name: Asha", *LINES[3:5], "Expiry Date: 2030-01-01"])
    text = everything(at).lower()
    denial = "does not mean that a document is authentic"
    assert denial in text
    for claim in ("is authentic.", "is genuine", "verified as", "no fraud", "document is valid"):
        assert claim not in text.replace(denial, "")
    assert "not a decision about authenticity" in text


def llm_down_page():
    """Runs inside AppTest: the model was requested but Ollama is not reachable."""
    import datetime

    import app
    from modules.document_intelligence import extraction
    from modules.document_intelligence.local_llm import LocalLLMError
    from modules.document_intelligence.ocr import OCRResult
    from modules.integration.analysis import analyze_document
    import streamlit as st

    class FakeOCR:
        def extract(self, image):
            lines = ["INVOICE", "Invoice No: A-1"]
            blocks = [{"text": t, "confidence": .9, "bbox": {"x1": 0, "y1": 30 * i, "x2": 200, "y2": 30 * i + 20}}
                      for i, t in enumerate(lines)]
            return OCRResult("\n".join(lines), blocks, "paddleocr", [])

    def down(*args, **kwargs):
        raise LocalLLMError("Cannot reach local Ollama at http://localhost:11434")
    extraction.generate_json = down
    app.show(analyze_document(st.session_state["content"], "doc.png", ocr=FakeOCR(), use_llm=True,
                              today=datetime.date(2026, 12, 1)))


def test_unreachable_model_is_shown_prominently():
    at = AppTest.from_function(llm_down_page, default_timeout=60)
    at.session_state["content"] = CONTENT
    at.run()
    assert not at.exception
    assert any("local model was not used" in w.value for w in at.warning)


def test_model_warning_is_absent_when_not_requested():
    assert not any("local model was not used" in w.value for w in run(LINES).warning)


def test_unreadable_document():
    at = run([])
    assert "could not be read" in everything(at) and any("No fields" in w.value for w in at.warning)


def test_review_mark_is_saved(local_reviews):
    at = run(LINES)
    at.text_area[0].set_value("check expiry")
    at.button[0].click().run()
    assert not at.exception and at.success
    (mark,) = reviews.load_marks(hashlib.sha256(CONTENT).hexdigest(), local_reviews / "reviews")
    assert (mark.status, mark.note) == ("needs_review", "check expiry")


def test_corrupt_review_file_is_reported(local_reviews):
    path = local_reviews / "reviews" / f"{hashlib.sha256(CONTENT).hexdigest()}.json"
    path.parent.mkdir()
    path.write_text("{broken", encoding="utf-8")
    at = run(LINES)
    assert any("could not be read" in e.value for e in at.error)


def test_start_page():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not at.exception and "does not decide" in at.info[0].value
    assert at.sidebar.multiselect[0].value == [] and at.sidebar.checkbox[0].value is False


def test_invalid_upload_shows_an_error(monkeypatch):
    shown = []
    upload = SimpleNamespace(file_id="1", name="a.pdf", getvalue=lambda: b"not a pdf")
    monkeypatch.setattr(app.st, "file_uploader", lambda *a, **k: upload)
    monkeypatch.setattr(app, "ocr_engine", lambda: None)
    monkeypatch.setattr(app.st, "error", shown.append)
    monkeypatch.setattr(app, "show", lambda a: pytest.fail("must not show a result"))
    app.main()
    assert shown == ["This document could not be processed."]


@pytest.mark.parametrize("value,text", [([{"label": "A", "value": "1"}], "A: 1"), (["x", 2], "x; 2"), (5, "5")])
def test_display_value(value, text):
    assert app.display_value(value) == text
