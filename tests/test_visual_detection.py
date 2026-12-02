"""Visual presence detectors on generated pages. Presence only; nothing here verifies authenticity."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import pymupdf
import numpy as np
import pytest
import zxingcpp

from modules import visual_detection as vd

WHITE = (255, 255, 255)
RED, BLUE = (35, 20, 190), (170, 50, 30)  # BGR


def page(h=1754, w=1240, lines=18):
    """A white A4 page at 150 dpi with ordinary black body text."""
    im = np.full((h, w, 3), 255, np.uint8)
    for k in range(lines):
        cv2.putText(im, "Invoice total amount 2026 service customer", (90, 160 + 40 * k), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (20, 20, 20), 2, cv2.LINE_AA)
    return im


def barcode_page(text, fmt="Code128", dpi=220, width_pt=273):
    """Barcode placed in a PDF and rendered, as the pipeline renders uploads."""
    code = np.array(zxingcpp.write_barcode_to_image(zxingcpp.create_barcode(text, getattr(zxingcpp.BarcodeFormat, fmt)),
                                                    scale=4))
    pdf = pymupdf.open()
    p = pdf.new_page()
    p.insert_text((42, 60), "DOCUMENT BARCODE", fontsize=9)
    p.insert_image(pymupdf.Rect(42, 80, 42 + width_pt, 165), stream=cv2.imencode(".png", code)[1].tobytes(),
                   keep_proportion=False)
    pix = p.get_pixmap(dpi=dpi, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)[:, :, ::-1].copy()


# ---------------------------------------------------------------- codes

@pytest.mark.parametrize("fmt,text", [("Code128", "INV0001"), ("Code39", "AB12CD"), ("EAN13", "590123412345")])
def test_barcodes_are_decoded(fmt, text):
    result = vd.detect_barcode(barcode_page(text, fmt))
    assert result["detected"] and result["decoded"] and text in result["data"] and result["method"] == "zxing-cpp"
    assert result["codes"][0]["type"] == fmt and result["bounding_boxes"][0]["width"] > 0


INVOICE = Path(__file__).parents[1] / "data" / "test_samples" / "valid" / "INV-0001.pdf"


@pytest.mark.skipif(not INVOICE.exists(), reason="verification team's sample invoices are not present")
def test_thin_bars_need_the_smoothed_pass():
    """On the team's invoices at 220 dpi the bars are 2-3 px wide; a single unsmoothed pass reads nothing."""
    from modules.document_intelligence.ingestion import load_document

    im = load_document(INVOICE.read_bytes(), INVOICE.name).pages[0]["image"]
    assert not zxingcpp.read_barcodes(im, formats=zxingcpp.BarcodeFormat.Code128)
    assert vd.detect_barcode(im)["data"] == "INV0001"


def test_itf_is_not_read():
    assert "ITF" not in str(vd._barcode_formats())
    assert not vd.detect_barcode(barcode_page("12345678", "ITF"))["detected"]


@pytest.mark.parametrize("image", [np.full((400, 300, 3), 255, np.uint8), page()])
def test_no_codes_on_plain_pages(image):
    assert not vd.detect_barcode(image)["detected"] and not vd.detect_qr(image)["detected"]


def test_qr_is_read_with_zxing():
    code = cv2.resize(cv2.QRCodeEncoder_create().encode('{"name": "A"}'), None, fx=8, fy=8,
                      interpolation=cv2.INTER_NEAREST)
    im = np.full((600, 600, 3), 255, np.uint8)
    im[100:100 + code.shape[0], 120:120 + code.shape[1]] = code[..., None]
    result = vd.detect_qr(im)
    assert result["data"] == '{"name": "A"}' and result["method"] == "zxing-cpp"


def test_without_zxing_the_opencv_path_still_returns_the_same_keys(monkeypatch):
    monkeypatch.setattr(vd, "zxingcpp", None)
    for result in (vd.detect_qr(page()), vd.detect_barcode(page())):
        assert {"detected", "decoded", "data", "count", "codes", "bounding_boxes", "method"} <= set(result)


def test_opencv_multi_qr_error_is_recorded_when_fallback_finds_nothing(monkeypatch):
    class BrokenMulti:
        def detectAndDecodeMulti(self, image):
            raise cv2.error("multi-qr failure")

        def detectAndDecode(self, image):
            return "", None, None

    monkeypatch.setattr(vd, "zxingcpp", None)
    monkeypatch.setattr(cv2, "QRCodeDetector", BrokenMulti)
    result = vd.detect_qr(page())
    assert result["detected"] is False and "multi-qr failure" in result["error"]


@pytest.mark.parametrize("bad", [None, np.zeros((0, 0, 3), np.uint8), "not an image"])
def test_invalid_input_is_reported_not_raised(bad):
    for detect in (vd.detect_qr, vd.detect_barcode, vd.detect_stamp_presence, vd.detect_signature_presence):
        result = detect(bad)
        assert result["detected"] is False and result["error"]


# ---------------------------------------------------------------- stamps

def stamp(im, colour=RED, shape="ring", x=800, y=1300):
    if shape == "ring":
        cv2.ellipse(im, (x, y), (170, 100), 0, 0, 360, colour, 7)
    else:
        cv2.rectangle(im, (x - 170, y - 70), (x + 170, y + 70), colour, 6)
    cv2.putText(im, "APPROVED", (x - 120, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 1.3, colour, 3)
    return im


@pytest.mark.parametrize("colour,shape", [(RED, "ring"), (BLUE, "box"), ((140, 40, 120), "ring")])
def test_stamp_outline_enclosing_marks_is_found(colour, shape):
    result = vd.detect_stamp_presence(stamp(page(), colour, shape))
    assert result["detected"] and result["region_count"] == 1
    box = result["candidates"][0]
    assert box["x"] < 800 < box["x"] + box["width"] and box["y"] < 1300 < box["y"] + box["height"]


def coloured_text(im):
    cv2.putText(im, "NOT VALID - FICTIONAL DATA FOR TESTING ONLY", (150, 1650), cv2.FONT_HERSHEY_SIMPLEX, 1.0, RED, 2)
    return im


def coloured_heading_and_bar(im):
    cv2.putText(im, "COLOURED HEADING LTD", (90, 90), cv2.FONT_HERSHEY_TRIPLEX, 2.0, BLUE, 3)
    cv2.rectangle(im, (60, 1500), (1180, 1560), RED, -1)
    return im


def coloured_rule_and_logo(im):
    cv2.line(im, (90, 130), (1150, 130), RED, 6)
    cv2.circle(im, (150, 60), 45, BLUE, -1)
    return im


def coloured_box_with_black_text(im):
    cv2.rectangle(im, (700, 1300), (1150, 1400), BLUE, 4)
    cv2.putText(im, "Customer copy", (720, 1360), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    return im


@pytest.mark.parametrize("draw", [lambda im: im, coloured_text, coloured_heading_and_bar, coloured_rule_and_logo,
                                  coloured_box_with_black_text])
def test_printed_colour_is_not_a_stamp(draw):
    assert not vd.detect_stamp_presence(draw(page()))["detected"]


def test_greyscale_scan_has_no_stamp():
    grey = cv2.cvtColor(cv2.cvtColor(stamp(page()), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert not vd.detect_stamp_presence(grey)["detected"]


# ---------------------------------------------------------------- signatures

def signature(im, x=150, y=1500, colour=(20, 20, 30), length=380):
    points = np.array([(x + length * j / 200, y + 28 * math.sin(7 * j / 30) + 14 * math.sin(13 * j / 30))
                       for j in range(200)], np.int32)
    cv2.polylines(im, [points], False, colour, 4, cv2.LINE_AA)
    return im


@pytest.mark.parametrize("colour", [(20, 20, 30), (140, 40, 20)])
def test_signature_strokes_are_found(colour):
    result = vd.detect_signature_presence(signature(page(), colour=colour))
    assert result["detected"] and result["candidates"][0]["width"] > 200


def test_signature_on_a_signing_line_is_found():
    im = signature(page())
    cv2.line(im, (100, 1530), (600, 1530), (0, 0, 0), 2)
    assert vd.detect_signature_presence(im)["detected"]


def underlined_text(im):
    cv2.putText(im, "Authorised signatory", (100, 1500), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.line(im, (100, 1510), (700, 1510), (0, 0, 0), 2)
    return im


def table(im):
    for k in range(5):
        cv2.line(im, (90, 1300 + 40 * k), (1150, 1300 + 40 * k), (0, 0, 0), 2)
    for x in (90, 500, 1150):
        cv2.line(im, (x, 1300), (x, 1460), (0, 0, 0), 2)
    return im


def large_heading(im):
    cv2.putText(im, "TAX INVOICE", (300, 1550), cv2.FONT_HERSHEY_TRIPLEX, 3.0, (0, 0, 0), 5)
    return im


@pytest.mark.parametrize("draw", [lambda im: im, underlined_text, table, large_heading])
def test_printed_marks_are_not_signatures(draw):
    assert not vd.detect_signature_presence(draw(page()))["detected"]


@pytest.mark.parametrize("angle", [8, 20])
def test_straight_slanted_line_is_not_a_signature(angle):
    im = page()
    cv2.line(im, (150, 1450), (550, int(1450 + 400 * math.tan(math.radians(angle)))), (20, 20, 30), 4)
    assert not vd.detect_signature_presence(im)["detected"]


@pytest.mark.parametrize("colour,shape", [(RED, "ring"), (BLUE, "box"), ((140, 40, 120), "ring")])
@pytest.mark.parametrize("x,y", [(600, 1320), (650, 1260), (700, 1350)])
def test_signature_across_a_stamp_finds_both(colour, shape, x, y):
    """Dark ink touching the stamp's coloured ink bridges the outline, and only the stamp's own
    colour is removed before the signature search, so a signature across a stamp keeps both."""
    im = signature(stamp(page(), colour, shape), x=x, y=y)
    result = vd.detect_stamp_presence(im)
    assert result["detected"] and result["region_count"] == 1
    assert vd.detect_signature_presence(im)["detected"]


def test_stamp_next_to_black_text_is_found_once():
    """The colour-only and the bridged mask both see this stamp; it is reported once."""
    im = stamp(page(lines=30), x=600, y=700)
    result = vd.detect_stamp_presence(im)
    assert result["detected"] and result["region_count"] == 1


def test_known_gap_signature_in_the_stamps_own_colour():
    """Documented limitation: a signature in the stamp's own ink colour merges with the outline, so
    the shape no longer looks like a stamp. The signature itself is still found. Update when fixed."""
    im = signature(stamp(page(), BLUE, "box"), x=600, y=1320, colour=BLUE)
    assert not vd.detect_stamp_presence(im)["detected"]
    assert vd.detect_signature_presence(im)["detected"]


def test_stamp_text_is_not_a_signature():
    assert not vd.detect_signature_presence(stamp(page(), shape="box"))["detected"]


def test_results_never_claim_authenticity():
    results = [vd.detect_stamp_presence(stamp(page())), vd.detect_signature_presence(signature(page()))]
    for result in results:
        assert not any(word in str(result).lower() for word in ("authentic", "genuine", "verified", "valid"))
    assert "does not verify" in vd.detect_signature_presence.__doc__ and "not stamp authentication" in \
        vd.detect_stamp_presence.__doc__
