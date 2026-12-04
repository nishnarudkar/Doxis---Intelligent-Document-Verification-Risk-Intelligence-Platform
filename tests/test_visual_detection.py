
import cv2
import numpy as np
import pytest

from modules.visual_detection import (
    detect_qr,
    detect_barcode,
    detect_stamp_presence,
    detect_signature_presence,
    analyze_image_quality,
)


# --------------------------------------------------
# Helper: Create a blank white image
# --------------------------------------------------

def blank_image(width=600, height=600):
    return np.full((height, width, 3), 255, dtype=np.uint8)


# --------------------------------------------------
# 1. QR Code Detection Tests
# --------------------------------------------------

def test_qr_detection_on_blank_image():
    image = blank_image()

    result = detect_qr(image)

    assert result["detected"] is False


def test_real_qr_code_detection():
    import qrcode

    qr = qrcode.make("DOXIS-INV-1001")
    image = cv2.cvtColor(
        np.array(qr.convert("RGB")),
        cv2.COLOR_RGB2BGR
    )

    result = detect_qr(image)

    assert result["detected"] is True
    assert len(result.get("codes", [])) >= 1


# --------------------------------------------------
# 2. Barcode Detection Tests
# --------------------------------------------------

def test_barcode_detection_on_blank_image():
    image = blank_image()

    result = detect_barcode(image)

    assert result["detected"] is False


def test_barcode_detection_with_generated_code():
    from barcode import Code128
    from barcode.writer import ImageWriter
    from PIL import Image
    import io

    barcode_data = Code128(
        "DOXIS1001",
        writer=ImageWriter()
    )

    buffer = io.BytesIO()
    barcode_data.write(buffer)

    buffer.seek(0)

    pil_image = Image.open(buffer).convert("RGB")

    image = cv2.cvtColor(
        np.array(pil_image),
        cv2.COLOR_RGB2BGR
    )

    result = detect_barcode(image)

    assert result["detected"] is True


# --------------------------------------------------
# 3. Stamp Detection Tests
# --------------------------------------------------

def test_stamp_detection_on_blank_image():
    image = blank_image()

    result = detect_stamp_presence(image)

    assert result["detected"] is False


def test_red_circular_stamp_detection():
    image = blank_image()

    cv2.circle(
        image,
        (300, 300),
        90,
        (0, 0, 220),
        5
    )

    cv2.putText(
        image,
        "APPROVED",
        (235, 305),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 220),
        2
    )

    result = detect_stamp_presence(image)

    assert result["detected"] is True


# --------------------------------------------------
# 4. Signature Detection Tests
# --------------------------------------------------

def test_signature_detection_on_blank_image():
    image = blank_image()

    result = detect_signature_presence(image)

    assert result["detected"] is False


def test_handwritten_signature_detection():
    image = blank_image()

    points = np.array([
        [100, 470],
        [140, 430],
        [180, 480],
        [220, 420],
        [260, 465],
        [310, 435],
        [360, 480],
        [410, 430],
        [470, 465],
    ], dtype=np.int32)

    cv2.polylines(
        image,
        [points],
        False,
        (0, 0, 0),
        3
    )

    result = detect_signature_presence(image)

    assert result["detected"] is True


# --------------------------------------------------
# 5. Image Quality Tests
# --------------------------------------------------

def test_image_quality_on_blank_image():
    image = blank_image()

    result = analyze_image_quality(image)

    assert isinstance(result, dict)


def test_image_quality_on_invalid_image():
    result = analyze_image_quality(None)

    assert isinstance(result, dict)
    assert result.get("error") is not None


# --------------------------------------------------
# 6. Invalid Input Tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "detector",
    [
        detect_qr,
        detect_barcode,
        detect_stamp_presence,
        detect_signature_presence,
    ]
)
def test_detectors_handle_invalid_input(detector):
    result = detector(None)

    assert isinstance(result, dict)
    assert result.get("error") is not None


# --------------------------------------------------
# 7. Detection Result Structure Tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "detector",
    [
        detect_qr,
        detect_barcode,
        detect_stamp_presence,
        detect_signature_presence,
    ]
)
def test_detector_result_contains_required_fields(detector):
    result = detector(blank_image())

    assert isinstance(result, dict)
    assert "detected" in result
    assert "method" in result
