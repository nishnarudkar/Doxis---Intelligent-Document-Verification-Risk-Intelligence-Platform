"""Receipts: recognised by structure, bare "TOTAL 91,000" labels, currency markers, dates with times."""

from __future__ import annotations

import pytest

from modules.document_intelligence.classification import classify_document
from modules.document_intelligence.label_extraction import extract_by_labels, label_key
from schemas.common import BoundingBox, DocumentType
from schemas.extraction import OCRTextBlock, PageExtraction
from utils.values import parse_date


def page(*rows):
    """rows: [(text, x1, y1, x2)], each 20 px high."""
    blocks = [OCRTextBlock(text=t, confidence=.95, bbox=BoundingBox(x1=x1, y1=y, x2=x2, y2=y + 20))
              for t, x1, y, x2 in rows]
    return [PageExtraction(page_number=1, text="\n".join(b.text for b in blocks), text_blocks=blocks,
                           ocr_engine="paddleocr")]


def fields(*rows):
    return {k: v.value for k, v in extract_by_labels(page(*rows), DocumentType.INVOICE).items()}


@pytest.mark.parametrize("text", [
    "J.STB PROMO 17500 Y.B.BAT 46000 TOTAL 91000 CASH 91000",           # no title at all
    "OJC MARKETING Cash Bill Invoce No PEGIV Date TOTAL: 170.00 VISA CARD",
    "SMINEMTL 24.000 SUB TOA 28,000 TOTAL SALES 28.000 CASH 100.000 CHANGE 72.000",
    "PETRON BKT LANJAN Store No. 129077 A2 double mint 3.00 Tota1 RM 4.90 GST RM 0.28 Cash 5.00",
    "Official Receipt No. 42 received with thanks",
])
def test_receipts_are_invoices(text):
    assert classify_document(text)[0] == DocumentType.INVOICE


@pytest.mark.parametrize("text,kind", [
    ("STATEMENT OF MARKS Roll Number 12 Total Marks 450 Result Pass", DocumentType.ACADEMIC_MARKSHEET),
    ("Grade report. Physics 80 Chemistry 70 Total 450 out of 600", DocumentType.GENERAL),  # no till word
    ("Rent agreement between landlord and tenant. Monthly rent 12000, total 24000 paid in cash",
     DocumentType.RENTAL_AGREEMENT),
    ("Meeting notes. We discussed the total budget of 2026 and the cash flow.", DocumentType.GENERAL),
    ("Library card. Total of 3 items may be borrowed; cash fines apply.", DocumentType.GENERAL),
    ("Project request. Total cost of project: $ 58,500. Reason for change: new scope", DocumentType.GENERAL),
    ("Sample sheet. Total % 92081358 cash", DocumentType.GENERAL),
    ("House of Representatives. Bill No. 1453, an act concerning tobacco", DocumentType.GENERAL),
    ("Date of receipt: 12 March. Comments:", DocumentType.GENERAL),
])
def test_other_documents_with_totals_are_not_receipts(text, kind):
    assert classify_document(text)[0] == kind


def test_bare_total_with_an_amount_on_its_row():
    got = fields(("SUBTOTAL", 20, 100, 140), ("11,000", 300, 102, 380),
                 ("TOTAL", 20, 130, 100), ("11,000", 300, 131, 380), ("CASH", 20, 160, 90), ("20,000", 300, 160, 380))
    assert got["subtotal_amount"] == "11,000" and got["total_amount"] == "11,000"


def test_bare_total_without_an_amount_is_not_a_label():
    got = fields(("TOTAL", 20, 100, 100), ("SATISFACTION GUARANTEED", 300, 100, 600),
                 ("TOTAL", 20, 200, 100), ("1,500.00", 20, 222, 120))  # amount below, not beside
    assert "total_amount" not in got


def test_currency_marker_in_the_label():
    got = fields(("Excluded GST Sub Total (RM) :", 20, 100, 300), ("411.50", 400, 100, 470),
                 ("Total (RM) :", 20, 130, 150), ("436.20", 400, 130, 470),
                 ("Total :", 20, 300, 90), ("411.50", 400, 300, 470))   # GST summary table further down
    assert got["total_amount"] == "436.20"


def test_bare_date_with_the_date_below_or_beside():
    assert fields(("Date", 20, 100, 70), ("15/01/201911:05:16AM", 20, 122, 260))["invoice_date"] == "15/01/201911:05:16AM"
    assert fields(("Date", 20, 100, 70), ("09/02/2018", 200, 101, 320))["invoice_date"] == "09/02/2018"
    assert "invoice_date" not in fields(("Date", 20, 100, 70), ("Cashier", 20, 122, 120))


@pytest.mark.parametrize("text,key", [
    ("Total (RM) :", "total"), ("Tota1", "total"), ("Sub Total (RM)", "sub_total"), ("TOTAL", "total"),
    ("Invoice No", "invoice_no"), ("Form 16", "form_16"), ("1st Semester", "1st_semester"), ("GST@6%", "gst_6"),
])
def test_label_key(text, key):
    assert label_key(text) == key


@pytest.mark.parametrize("text,iso", [
    ("15/01/2019 11:05:16AM", "2019-01-15"), ("15/01/201911:05:16AM", "2019-01-15"),
    ("02/01/20192:47:14PM", "2019-01-02"), ("15/01/19 9:05 pm", "2019-01-15"),
    ("3 March 2026 10:00", "2026-03-03"), ("09/02/2018", "2018-02-09"),
    ("12:30", None), ("2026-13-01 10:00", None), ("31/02/2019 10:00", None),
])
def test_dates_followed_by_a_time(text, iso):
    assert parse_date(text) == iso


def test_payable_total_wins_over_the_gst_summary_total():
    got = fields(("Total Sales (Excluding GST)", 20, 100, 300), ("67.92", 400, 100, 470),
                 ("Total Sales Inclusive of GST):", 20, 130, 330), ("72.00", 400, 130, 470),
                 ("GST SUMMARY", 20, 200, 200), ("Total :", 20, 230, 90), ("67.92", 400, 230, 470))
    assert got["total_amount"] == "72.00"


@pytest.mark.parametrize("filler", [":", "RM", " . "])
def test_stray_colon_or_currency_is_not_the_value(filler):
    got = fields(("TOTAL", 20, 100, 100), (filler, 200, 100, 220), ("21.60", 400, 100, 470))
    assert got["total_amount"] == "21.60"


def test_a_dash_still_means_blank():
    assert "discount_amount" not in fields(("Discount:", 20, 100, 120), ("-", 200, 100, 210), ("5.00", 20, 400, 80))


def test_currency_code_is_the_value_of_the_currency_field():
    assert fields(("Currency:", 20, 100, 120), ("INR", 200, 100, 240))["currency"] == "INR"


@pytest.mark.parametrize("degrees", [0, 6.5, -12, 180])
def test_boxes_on_a_straightened_page_map_back_to_the_original(degrees):
    """The public-dataset evaluator compares OCR boxes with annotations on the original image."""
    import numpy as np

    from modules.document_intelligence.ocr import rotate_page, unrotate_box
    image = np.full((300, 500, 3), 255, np.uint8)
    image[100:120, 200:260] = 0
    turned = rotate_page(image, degrees)
    ys, xs = np.where(turned[..., 0] < 128)
    back = unrotate_box({"x1": xs.min(), "y1": ys.min(), "x2": xs.max() + 1, "y2": ys.max() + 1}, degrees, image.shape)
    assert back["x1"] <= 202 and back["y1"] <= 102 and back["x2"] >= 258 and back["y2"] >= 118   # covers the original
    assert back["x2"] - back["x1"] < 75 and back["y2"] - back["y1"] < 50                          # and not much more


@pytest.mark.parametrize("text,value", [("Date.09/02/2018", "09/02/2018"), ("Date29/01/2018", "29/01/2018"),
                                        ("Date23/2/2018 20:04:08", "23/2/2018 20:04:08")])
def test_date_glued_to_its_label(text, value):
    assert fields((text, 20, 100, 260))["invoice_date"] == value


def test_unlabelled_date_line_on_a_receipt():
    got = extract_by_labels(page(("GSTIDNo.002017808384", 20, 100, 300), ("08/01/2018", 20, 130, 160),
                                 ("Cashier:123", 20, 160, 160)), DocumentType.INVOICE)
    assert got["invoice_date"].value == "08/01/2018" and got["invoice_date"].extraction_method == "date_line"
    assert got["invoice_date"].evidence[0].text == "08/01/2018"


def test_unlabelled_date_needs_a_single_distinct_date():
    assert "invoice_date" not in fields(("08/01/2018", 20, 130, 160), ("31/08/2020", 20, 400, 160))
    # the same date printed twice is still one date
    assert fields(("23.03.18", 20, 130, 120), ("14:59", 200, 130, 260), ("23.03.18", 20, 400, 120))["invoice_date"] == "23.03.18"


def test_labelled_date_wins_and_other_types_are_untouched():
    assert fields(("Invoice Date: 03/11/2026", 20, 100, 300), ("01/01/2026", 20, 400, 140))["invoice_date"] == "03/11/2026"
    other = extract_by_labels(page(("08/01/2018", 20, 130, 160)), DocumentType.CERTIFICATE)
    assert not any(f.extraction_method == "date_line" for f in other.values())
