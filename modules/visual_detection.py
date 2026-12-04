
"""
DOXIS - Visual Detection Engine
--------------------------------
Detects:
- QR codes
- 1D barcodes
- Stamp-like regions
- Signature-like regions
- Document image quality

Important:
- Stamp/signature outputs are visual candidates only.
- They do NOT authenticate a document, stamp or signer.
- Confidence values are heuristic scores, not calibrated probabilities.
"""

from __future__ import annotations

from typing import Any, Iterable

import cv2
import numpy as np

try:
    import zxingcpp
except ImportError:
    zxingcpp = None


# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------

DEFAULT_QUALITY_THRESHOLDS = {
    "blur_min": 100.0,
    "brightness_min": 60.0,
    "brightness_max": 220.0,
    "contrast_min": 30.0,
    "min_width": 800,
    "min_height": 800,
}

STAMP_HSV_RANGES = (
    ((0, 45, 35), (12, 255, 255)),
    ((168, 45, 35), (179, 255, 255)),
    ((85, 35, 30), (135, 255, 255)),
    ((125, 30, 35), (165, 255, 255)),
)


# ---------------------------------------------------------------------------
# 2. IMAGE VALIDATION AND NORMALIZATION
# ---------------------------------------------------------------------------

def _validate_image(image: np.ndarray) -> np.ndarray:
    """Validate image structure."""

    if image is None:
        raise ValueError("Image is None")

    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array")

    if image.size == 0:
        raise ValueError("Image is empty")

    if image.ndim not in (2, 3):
        raise ValueError("Image must have 2 or 3 dimensions")

    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError("Colour image must have 3 or 4 channels")

    if image.shape[0] < 2 or image.shape[1] < 2:
        raise ValueError("Image dimensions are too small")

    if not np.issubdtype(image.dtype, np.number):
        raise TypeError("Image pixels must use a numeric data type")

    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all():
            raise ValueError("Image contains NaN or infinite pixel values")

    return image


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert supported numeric image arrays safely to uint8."""

    if image.dtype == np.uint8:
        return image

    values = image.astype(np.float32, copy=False)

    if not np.isfinite(values).all():
        raise ValueError("Image contains invalid pixel values")

    low = float(values.min())
    high = float(values.max())

    if high == low:
        return np.zeros(image.shape, dtype=np.uint8)

    if np.issubdtype(image.dtype, np.floating) and low >= 0 and high <= 1:
        values = values * 255.0

    elif low < 0:
        values = values - low
        high = float(values.max())

        if high > 0:
            values = values * (255.0 / high)

    elif high > 255:
        values = values * (255.0 / high)

    return np.clip(values, 0, 255).astype(np.uint8)


def _to_bgr(image: np.ndarray) -> np.ndarray:
    """Normalize grayscale, BGR and BGRA images to uint8 BGR."""

    _validate_image(image)
    image = _to_uint8(image)

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if image.shape[2] == 3:
        return np.ascontiguousarray(image)

    bgr = image[:, :, :3].astype(np.float32)
    alpha = image[:, :, 3:4].astype(np.float32) / 255.0

    result = bgr * alpha + 255.0 * (1.0 - alpha)

    return np.clip(result, 0, 255).astype(np.uint8)


def _gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(_to_bgr(image), cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------------------
# 3. GEOMETRY AND PREPROCESSING
# ---------------------------------------------------------------------------

def _get_bounding_box(
    points: Any,
    image_shape: tuple | None = None
) -> dict:
    """Convert polygon coordinates into a bounded rectangle."""

    coords = np.asarray(points, dtype=np.float32)

    if coords.size < 4 or coords.size % 2:
        raise ValueError("Bounding-box points are malformed")

    coords = coords.reshape(-1, 2)

    if not np.isfinite(coords).all():
        raise ValueError("Bounding-box coordinates are invalid")

    x_min = int(np.floor(coords[:, 0].min()))
    y_min = int(np.floor(coords[:, 1].min()))
    x_max = int(np.ceil(coords[:, 0].max()))
    y_max = int(np.ceil(coords[:, 1].max()))

    if image_shape is not None:
        height, width = image_shape[:2]

        x_min = int(np.clip(x_min, 0, width - 1))
        y_min = int(np.clip(y_min, 0, height - 1))
        x_max = int(np.clip(x_max, x_min + 1, width))
        y_max = int(np.clip(y_max, y_min + 1, height))

    return {
        "x": x_min,
        "y": y_min,
        "width": max(1, x_max - x_min),
        "height": max(1, y_max - y_min),
    }


def _image_variants(
    image: np.ndarray,
    include_upscaled: bool = True
) -> list[tuple[str, np.ndarray]]:
    """Generate ordered image variants for QR/barcode decoding."""

    gray = _gray(image)

    variants = [("grayscale", gray)]

    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    variants.append(("smoothed_3x3", smooth))

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    ).apply(gray)

    variants.append(("clahe", clahe))

    if include_upscaled:
        for factor in (2, 3):
            enlarged = cv2.resize(
                smooth,
                None,
                fx=factor,
                fy=factor,
                interpolation=cv2.INTER_CUBIC
            )
            variants.append((f"smoothed_upscale_{factor}x", enlarged))

    adaptive = cv2.adaptiveThreshold(
        clahe,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    variants.append(("adaptive_threshold", adaptive))

    unique = []
    seen = set()

    for name, candidate in variants:
        sample = candidate[
            ::max(1, candidate.shape[0] // 32),
            ::max(1, candidate.shape[1] // 32)
        ]

        fingerprint = (
            candidate.shape,
            candidate.dtype.str,
            hash(sample.tobytes())
        )

        if fingerprint not in seen:
            seen.add(fingerprint)
            unique.append((name, candidate))

    return unique


def _deduplicate_codes(codes: list[dict]) -> list[dict]:
    """Remove repeated detections across image variants."""

    result = []
    seen = set()

    for item in codes:
        box = item.get("bounding_box", {})

        key = (
            str(item.get("type", "")),
            str(item.get("data", "")).strip(),
            round(box.get("x", 0) / 8),
            round(box.get("y", 0) / 8),
        )

        if key not in seen:
            seen.add(key)
            result.append(item)

    return result


def _code_result(codes: list[dict], method: str) -> dict:
    """Build the standard QR/barcode result."""

    decoded = [item for item in codes if item.get("decoded")]

    return {
        "detected": bool(codes),
        "decoded": bool(decoded),
        "data": decoded[0]["data"] if decoded else "",
        "count": len(codes),
        "codes": codes,
        "bounding_boxes": [
            item["bounding_box"] for item in codes
        ],
        "method": method,
    }


# ---------------------------------------------------------------------------
# 4. ZXING CODE READER
# ---------------------------------------------------------------------------

def _read_codes(image: np.ndarray, formats: Any) -> list[dict]:
    """Decode codes using ZXing, starting with the original image."""

    if zxingcpp is None:
        return []

    variants = _image_variants(image)
    first_detection = []

    for variant_name, variant in variants:

        try:
            found_codes = zxingcpp.read_barcodes(
                variant,
                formats=formats
            )
        except Exception:
            continue

        current = []

        scale_x = variant.shape[1] / float(image.shape[1])
        scale_y = variant.shape[0] / float(image.shape[0])

        for found in found_codes:
            try:
                position = found.position

                points = [
                    (
                        position.top_left.x / scale_x,
                        position.top_left.y / scale_y
                    ),
                    (
                        position.top_right.x / scale_x,
                        position.top_right.y / scale_y
                    ),
                    (
                        position.bottom_right.x / scale_x,
                        position.bottom_right.y / scale_y
                    ),
                    (
                        position.bottom_left.x / scale_x,
                        position.bottom_left.y / scale_y
                    ),
                ]

                data = found.text or ""

                current.append({
                    "data": data,
                    "type": found.format.name,
                    "decoded": bool(data),
                    "bounding_box": _get_bounding_box(
                        points,
                        image.shape
                    ),
                    "preprocessing": variant_name,
                })

            except (AttributeError, TypeError, ValueError):
                continue

        if current and not first_detection:
            first_detection = current

        decoded = [
            item for item in current
            if item["decoded"]
        ]

        if decoded:
            return _deduplicate_codes(decoded)

    return _deduplicate_codes(first_detection)


def _barcode_formats():
    """Return supported linear barcode formats."""

    if zxingcpp is None:
        return None

    formats = zxingcpp.BarcodeFormat

    names = (
        "Code128",
        "Code39",
        "Code93",
        "EAN13",
        "EAN8",
        "UPCA",
        "UPCE",
    )

    selected = tuple(
        getattr(formats, name)
        for name in names
        if hasattr(formats, name)
    )

    return selected or None


# ---------------------------------------------------------------------------
# 5. QR CODE DETECTION
# ---------------------------------------------------------------------------

def _is_plausible_qr_candidate(item: dict) -> bool:
    """
    Reject geometrically implausible undecoded QR candidates.

    Successfully decoded QR codes are retained regardless of geometry.
    """

    if item.get("decoded"):
        return True

    box = item.get("bounding_box", {})

    try:
        x = float(box.get("x", 0))
        y = float(box.get("y", 0))
        width = float(box.get("width", 0))
        height = float(box.get("height", 0))
    except (TypeError, ValueError):
        return False

    if not all(
        np.isfinite(value)
        for value in (x, y, width, height)
    ):
        return False

    if width < 30 or height < 30:
        return False

    longest = max(width, height)
    shortest = min(width, height)

    if longest <= 0:
        return False

    aspect_ratio = shortest / longest

    # QR symbols are approximately square.
    if aspect_ratio < 0.70:
        return False

    return True


def _opencv_qr_variant(
    detector: cv2.QRCodeDetector,
    image: np.ndarray
) -> list[dict]:
    """Detect QR candidates in one preprocessed image variant."""

    codes = []

    try:
        success, decoded_info, points, _ = (
            detector.detectAndDecodeMulti(image)
        )

        if success and points is not None:

            for index, polygon in enumerate(points):

                data = (
                    decoded_info[index]
                    if decoded_info is not None
                    and index < len(decoded_info)
                    else ""
                )

                codes.append({
                    "data": data or "",
                    "type": "QR_CODE",
                    "decoded": bool(data),
                    "bounding_box": _get_bounding_box(
                        polygon,
                        image.shape
                    ),
                })

    except (
        cv2.error,
        AttributeError,
        TypeError,
        ValueError
    ):
        pass

    if not codes:
        try:
            data, points, _ = detector.detectAndDecode(image)

            if points is not None:
                codes.append({
                    "data": data or "",
                    "type": "QR_CODE",
                    "decoded": bool(data),
                    "bounding_box": _get_bounding_box(
                        points,
                        image.shape
                    ),
                })

        except (
            cv2.error,
            AttributeError,
            TypeError,
            ValueError
        ):
            pass

    return codes


def detect_qr(image: np.ndarray) -> dict:
    """Detect and decode QR codes."""

    try:
        image = _to_bgr(image)

        # Prefer ZXing.
        if zxingcpp is not None:
            try:
                codes = _read_codes(
                    image,
                    zxingcpp.BarcodeFormat.QRCode
                )

                if codes:
                    return _code_result(
                        codes,
                        "zxing-cpp"
                    )

            except (
                AttributeError,
                TypeError,
                ValueError,
                RuntimeError
            ):
                pass

        # OpenCV fallback.
        detector = cv2.QRCodeDetector()
        all_codes = []

        for variant_name, variant in _image_variants(
            image,
            include_upscaled=False
        ):

            codes = _opencv_qr_variant(
                detector,
                variant
            )

            for item in codes:
                item["preprocessing"] = variant_name

            plausible_codes = [
                item for item in codes
                if _is_plausible_qr_candidate(item)
            ]

            all_codes.extend(plausible_codes)

            if any(
                item.get("decoded")
                for item in plausible_codes
            ):
                break

        all_codes = _deduplicate_codes(all_codes)

        return _code_result(
            all_codes,
            "OpenCV QRCodeDetector"
        )

    except (
        ValueError,
        TypeError,
        cv2.error,
        RuntimeError
    ) as error:

        return {
            "detected": False,
            "decoded": False,
            "data": "",
            "count": 0,
            "codes": [],
            "bounding_boxes": [],
            "method": "QR detection",
            "error": str(error),
        }


# ---------------------------------------------------------------------------
# 6. LINEAR BARCODE DETECTION
# ---------------------------------------------------------------------------

def _opencv_barcode_result(image: np.ndarray) -> list[dict]:
    """Decode supported barcodes using OpenCV."""

    if not hasattr(cv2, "barcode_BarcodeDetector"):
        return []

    detector = cv2.barcode_BarcodeDetector()
    result = detector.detectAndDecode(image)

    if not isinstance(result, tuple):
        return []

    if len(result) == 4:
        success, decoded_info, decoded_types, points = result

    elif len(result) == 3:
        success, decoded_info, points = result
        decoded_types = None

    else:
        return []

    if not success or points is None:
        return []

    points = np.asarray(points)

    if points.ndim == 2:
        points = points.reshape(1, -1, 2)

    codes = []

    for index, polygon in enumerate(points):

        data = ""

        if decoded_info is not None and index < len(decoded_info):
            data = decoded_info[index] or ""

        barcode_type = "unknown"

        if decoded_types is not None and index < len(decoded_types):
            barcode_type = str(decoded_types[index])

        codes.append({
            "data": data,
            "type": barcode_type,
            "decoded": bool(data),
            "bounding_box": _get_bounding_box(
                polygon,
                image.shape
            ),
        })

    return codes


def detect_barcode(image: np.ndarray) -> dict:
    """Detect/decode linear barcodes using ZXing or OpenCV fallback."""

    try:
        image = _to_bgr(image)

        if zxingcpp is not None:
            formats = _barcode_formats()

            if formats is not None:
                codes = _read_codes(image, formats)

                if codes:
                    return _code_result(
                        codes,
                        "zxing-cpp"
                    )

        all_codes = []

        for variant_name, variant in _image_variants(image):

            try:
                codes = _opencv_barcode_result(variant)

            except (cv2.error, TypeError, ValueError):
                codes = []

            for item in codes:
                item["preprocessing"] = variant_name

            all_codes.extend(codes)

            if any(item["decoded"] for item in codes):
                break

        all_codes = _deduplicate_codes(all_codes)

        return _code_result(
            all_codes,
            "OpenCV BarcodeDetector"
        )

    except (
        ValueError,
        TypeError,
        cv2.error,
        RuntimeError
    ) as error:

        return {
            "detected": False,
            "decoded": False,
            "data": "",
            "count": 0,
            "codes": [],
            "bounding_boxes": [],
            "method": "Barcode detection",
            "error": str(error),
        }


# ---------------------------------------------------------------------------
# 7. STAMP-LIKE REGION DETECTION
# ---------------------------------------------------------------------------

def _cc(mask: np.ndarray):
    """Return connected-component information."""

    mask = (mask > 0).astype(np.uint8)

    _, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    return labels, stats, centroids


def _stamp_colour_mask(image: np.ndarray) -> np.ndarray:
    """Find common coloured stamp inks."""

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    combined = np.zeros(
        hsv.shape[:2],
        dtype=np.uint8
    )

    for lower, upper in STAMP_HSV_RANGES:
        combined |= cv2.inRange(
            hsv,
            np.array(lower, dtype=np.uint8),
            np.array(upper, dtype=np.uint8)
        )

    combined = cv2.morphologyEx(
        combined,
        cv2.MORPH_OPEN,
        np.ones((2, 2), np.uint8)
    )

    combined = cv2.morphologyEx(
        combined,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), np.uint8)
    )

    return combined


def _contour_circularity(contour: np.ndarray) -> float:

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if perimeter <= 0:
        return 0.0

    return float(
        np.clip(
            4.0 * np.pi * area / (perimeter * perimeter),
            0,
            1
        )
    )


def _stamp_regions(image: np.ndarray) -> list[dict]:
    """Detect enclosed coloured regions resembling stamp outlines."""

    height, width = image.shape[:2]
    mask = _stamp_colour_mask(image)

    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:
        return []

    hierarchy = hierarchy[0]

    min_area = max(
        120.0,
        height * width * 0.00004
    )

    candidates = []

    for index, contour in enumerate(contours):

        if hierarchy[index][3] != -1:
            continue

        child_index = hierarchy[index][2]

        if child_index == -1:
            continue

        x, y, box_w, box_h = cv2.boundingRect(contour)
        contour_area = float(cv2.contourArea(contour))

        if contour_area < min_area:
            continue

        if box_w < max(30, int(width * 0.08)):
            continue

        if box_h < max(35, int(height * 0.035)):
            continue

        if box_w > width * 0.65 or box_h > height * 0.45:
            continue

        aspect = box_w / float(max(box_h, 1))

        if not 0.55 <= aspect <= 3.5:
            continue

        child_area = float(
            cv2.contourArea(contours[child_index])
        )

        enclosure_ratio = child_area / max(contour_area, 1.0)

        if enclosure_ratio < 0.45:
            continue

        roi = mask[y:y + box_h, x:x + box_w]

        ink_area = int(cv2.countNonZero(roi))

        ink_density = (
            ink_area / float(max(box_w * box_h, 1))
        )

        shape_fill = (
            contour_area / float(max(box_w * box_h, 1))
        )

        circularity = _contour_circularity(contour)

        if shape_fill < 0.45:
            continue

        if not (
            circularity >= 0.25
            or shape_fill >= 0.65
        ):
            continue

        score = 0.0
        evidence = []

        score += 0.25
        evidence.append("closed enclosing outline")

        score += 0.25
        evidence.append("interior region enclosed by outline")

        if 0.65 <= aspect <= 3.0:
            score += 0.15
            evidence.append("stamp-like proportions")

        if 0.01 <= ink_density <= 0.55:
            score += 0.15
            evidence.append("sparse coloured ink inside region")

        if circularity >= 0.25 or shape_fill >= 0.65:
            score += 0.10
            evidence.append("ring-like or rectangular geometry")

        if ink_area >= min_area:
            score += 0.10
            evidence.append("sufficient coloured ink")

        candidates.append({
            "x": int(x),
            "y": int(y),
            "width": int(box_w),
            "height": int(box_h),
            "area": int(ink_area),
            "aspect_ratio": round(float(aspect), 3),
            "ink_density": round(float(ink_density), 4),
            "circularity": round(float(circularity), 4),
            "enclosed_regions": 1,
            "heuristic_score": round(min(score, 1.0), 3),
            "evidence": evidence,
        })

    candidates.sort(
        key=lambda item: item["heuristic_score"],
        reverse=True
    )

    unique = []

    for candidate in candidates:

        cx = candidate["x"] + candidate["width"] / 2
        cy = candidate["y"] + candidate["height"] / 2

        duplicate = False

        for kept in unique:

            kx = kept["x"] + kept["width"] / 2
            ky = kept["y"] + kept["height"] / 2

            if (
                abs(cx - kx)
                < min(candidate["width"], kept["width"]) * 0.25
                and
                abs(cy - ky)
                < min(candidate["height"], kept["height"]) * 0.25
            ):
                duplicate = True
                break

        if not duplicate:
            unique.append(candidate)

    return unique


def detect_stamp_presence(
    image: np.ndarray,
    min_score: float = 0.55
) -> dict:
    """Detect stamp-like marks without claiming authentication."""

    try:
        image = _to_bgr(image)
        candidates = _stamp_regions(image)

        selected = [
            item for item in candidates
            if item["heuristic_score"] >= float(min_score)
        ]

        mask = _stamp_colour_mask(image)

        return {
            "detected": bool(selected),
            "coloured_ink_ratio": round(
                float(np.mean(mask > 0)),
                6
            ),
            "region_count": len(selected),
            "candidate_count": len(candidates),
            "candidates": candidates,
            "method": "HSV colour + enclosing contour geometry",
            "score_type": "heuristic_not_probability",
        }

    except (ValueError, TypeError, cv2.error) as error:

        return {
            "detected": False,
            "coloured_ink_ratio": 0.0,
            "region_count": 0,
            "candidate_count": 0,
            "candidates": [],
            "method": "Stamp-like region detection",
            "error": str(error),
        }


# ---------------------------------------------------------------------------
# 8. SIGNATURE-LIKE REGION DETECTION
# ---------------------------------------------------------------------------

def _remove_document_lines(binary: np.ndarray) -> np.ndarray:
    """Remove long horizontal and vertical document rules."""

    height, width = binary.shape

    horizontal_length = max(25, width // 25)
    vertical_length = max(25, height // 30)

    horizontal = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (horizontal_length, 1)
        )
    )

    vertical = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (1, vertical_length)
        )
    )

    lines = cv2.bitwise_or(horizontal, vertical)

    lines = cv2.dilate(
        lines,
        np.ones((3, 3), np.uint8),
        iterations=1
    )

    return cv2.bitwise_and(
        binary,
        cv2.bitwise_not(lines)
    )


def _colour_exclusion_regions(image: np.ndarray) -> list[dict]:
    """Find coloured regions that should not be treated as signatures."""

    mask = _stamp_colour_mask(image)

    grouped = cv2.dilate(
        mask,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (25, 25)
        )
    )

    count, _, stats, _ = (
        cv2.connectedComponentsWithStats(
            grouped,
            connectivity=8
        )
    )

    regions = []

    for component_id in range(1, count):

        x, y, w, h, area = map(
            int,
            stats[component_id]
        )

        if area < 250 or w < 20:
            continue

        if h < image.shape[0] * 0.08:
            continue

        if w > image.shape[1] * 0.75:
            continue

        if h > image.shape[0] * 0.55:
            continue

        if w / float(max(h, 1)) > 3.5:
            continue

        regions.append({
            "x": x,
            "y": y,
            "width": w,
            "height": h,
        })

    return regions


def _signature_regions(
    image: np.ndarray,
    exclude: Iterable[dict] = ()
) -> list[dict]:
    """Find conservative handwriting-like candidates."""

    gray = _gray(image)

    original_h, original_w = gray.shape
    target_width = 1200

    scale = target_width / float(original_w)

    resized_h = max(
        2,
        int(round(original_h * scale))
    )

    gray = cv2.resize(
        gray,
        (target_width, resized_h),
        interpolation=(
            cv2.INTER_AREA
            if scale < 1
            else cv2.INTER_CUBIC
        )
    )

    threshold_value, _ = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    threshold_value = int(
        np.clip(threshold_value + 18, 90, 210)
    )

    binary = cv2.threshold(
        gray,
        threshold_value,
        255,
        cv2.THRESH_BINARY_INV
    )[1]

    for item in exclude:

        x = int(item["x"] * scale)
        y = int(item["y"] * scale)
        w = int(item["width"] * scale)
        h = int(item["height"] * scale)

        pad = 4

        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(target_width, x + w + pad)
        y2 = min(resized_h, y + h + pad)

        binary[y1:y2, x1:x2] = 0

    no_lines = _remove_document_lines(binary)

    grouping_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (11, 5)
    )

    grouped = cv2.dilate(
        no_lines,
        grouping_kernel,
        iterations=1
    )

    grouped = cv2.morphologyEx(
        grouped,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), np.uint8)
    )

    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            grouped,
            connectivity=8
        )
    )

    candidates = []

    for component_id in range(1, count):

        x, y, box_w, box_h, _ = map(
            int,
            stats[component_id]
        )

        if box_w < 0.18 * target_width or box_h < 9:
            continue

        if box_h > 0.16 * resized_h:
            continue

        if box_w > 0.70 * target_width:
            continue

        if y < 0.60 * resized_h:
            continue

        if y + box_h > 0.99 * resized_h:
            continue

        aspect = box_w / float(max(box_h, 1))

        if aspect < 1.8:
            continue

        ink_roi = no_lines[
            y:y + box_h,
            x:x + box_w
        ]

        ink_pixels = int(np.count_nonzero(ink_roi))

        density = (
            ink_pixels / float(max(box_w * box_h, 1))
        )

        if ink_pixels < 20 or not 0.008 <= density <= 0.35:
            continue

        centerline = []
        step = max(1, box_w // 100)

        for column in range(0, box_w, step):

            ys = np.flatnonzero(
                ink_roi[:, column] > 0
            )

            if ys.size:
                centerline.append(
                    float(np.median(ys))
                )

        if len(centerline) < 8:
            continue

        centerline = np.asarray(
            centerline,
            dtype=np.float32
        )

        x_axis = np.arange(
            len(centerline),
            dtype=np.float32
        )

        slope = np.polyfit(
            x_axis,
            centerline,
            1
        )

        residual = (
            centerline - np.polyval(slope, x_axis)
        )

        irregularity = float(
            np.std(residual) / max(box_h, 1)
        )

        if irregularity < 0.08:
            continue

        distance = cv2.distanceTransform(
            (ink_roi > 0).astype(np.uint8),
            cv2.DIST_L2,
            3
        )

        positive = distance[distance > 0]

        stroke_width = (
            float(2 * np.percentile(positive, 80))
            if positive.size
            else 0.0
        )

        _, _, local_stats, _ = (
            cv2.connectedComponentsWithStats(
                (ink_roi > 0).astype(np.uint8),
                connectivity=8
            )
        )

        meaningful_components = sum(
            1
            for row in local_stats[1:]
            if row[cv2.CC_STAT_AREA] >= 3
        )

        if not 1 <= meaningful_components <= 15:
            continue

        score = 0.0
        evidence = []

        score += 0.25
        evidence.append("limited connected handwriting strokes")

        score += 0.30
        evidence.append("irregular non-linear stroke path")

        if 0.015 <= density <= 0.30:
            score += 0.15
            evidence.append("sparse ink distribution")

        if 1 <= stroke_width <= max(12, box_h * 0.25):
            score += 0.15
            evidence.append("plausible stroke thickness")

        if aspect >= 2.5:
            score += 0.10
            evidence.append("wide signature-like layout")

        if box_w >= 0.12 * target_width:
            score += 0.05
            evidence.append("sufficient horizontal extent")

        candidates.append({
            "x": int(round(x / scale)),
            "y": int(round(y / scale)),
            "width": int(round(box_w / scale)),
            "height": int(round(box_h / scale)),
            "aspect_ratio": round(float(aspect), 3),
            "ink_density": round(float(density), 4),
            "stroke_width": round(float(stroke_width), 2),
            "irregularity": round(float(irregularity), 4),
            "component_count": int(meaningful_components),
            "heuristic_score": round(min(score, 1.0), 3),
            "evidence": evidence,
        })

    candidates.sort(
        key=lambda item: item["heuristic_score"],
        reverse=True
    )

    return candidates


def detect_signature_presence(
    image: np.ndarray,
    min_score: float = 0.55
) -> dict:
    """Detect handwriting-like marks without authenticating the signer."""

    try:
        image = _to_bgr(image)

        exclusions = (
            _stamp_regions(image)
            + _colour_exclusion_regions(image)
        )

        regions = _signature_regions(
            image,
            exclusions
        )

        selected = [
            item for item in regions
            if item["heuristic_score"] >= float(min_score)
        ]

        return {
            "detected": bool(selected),
            "candidate_count": len(selected),
            "all_candidate_count": len(regions),
            "candidates": regions,
            "method": (
                "Thresholding + document-line removal + stroke geometry"
            ),
            "score_type": "heuristic_not_probability",
        }

    except (ValueError, TypeError, cv2.error) as error:

        return {
            "detected": False,
            "candidate_count": 0,
            "all_candidate_count": 0,
            "candidates": [],
            "method": "Signature-like region detection",
            "error": str(error),
        }


# ---------------------------------------------------------------------------
# 9. DOCUMENT IMAGE QUALITY ANALYSIS
# ---------------------------------------------------------------------------

def analyze_image_quality(
    image: np.ndarray,
    thresholds: dict | None = None
) -> dict:
    """Calculate basic image-quality indicators."""

    try:
        image = _to_bgr(image)

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        height, width = gray.shape

        config = DEFAULT_QUALITY_THRESHOLDS.copy()

        if thresholds:
            unknown = set(thresholds) - set(config)

            if unknown:
                raise ValueError(
                    f"Unknown quality thresholds: {sorted(unknown)}"
                )

            config.update(thresholds)

        blur_score = float(
            cv2.Laplacian(gray, cv2.CV_64F).var()
        )

        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))
        dark_ratio = float(np.mean(gray < 40))
        bright_ratio = float(np.mean(gray > 245))

        blur_status = (
            "low_sharpness"
            if blur_score < config["blur_min"]
            else "acceptable"
        )

        brightness_status = (
            "too_dark"
            if brightness < config["brightness_min"]
            else "too_bright"
            if brightness > config["brightness_max"]
            else "acceptable"
        )

        contrast_status = (
            "low_contrast"
            if contrast < config["contrast_min"]
            else "acceptable"
        )

        resolution_status = (
            "low_resolution"
            if (
                width < config["min_width"]
                or height < config["min_height"]
            )
            else "acceptable"
        )

        statuses = (
            blur_status,
            brightness_status,
            contrast_status,
            resolution_status,
        )

        issue_count = sum(
            status != "acceptable"
            for status in statuses
        )

        overall = (
            "acceptable"
            if issue_count == 0
            else "review_recommended"
            if issue_count <= 2
            else "poor"
        )

        return {
            "width": int(width),
            "height": int(height),
            "blur_score": round(blur_score, 2),
            "brightness": round(brightness, 2),
            "contrast": round(contrast, 2),
            "dark_pixel_ratio": round(dark_ratio, 4),
            "bright_pixel_ratio": round(bright_ratio, 4),
            "blur_status": blur_status,
            "brightness_status": brightness_status,
            "contrast_status": contrast_status,
            "resolution_status": resolution_status,
            "overall_status": overall,
            "issue_count": int(issue_count),
            "thresholds_used": config,
            "method": "OpenCV image quality heuristics",
        }

    except (ValueError, TypeError, cv2.error) as error:

        return {
            "width": 0,
            "height": 0,
            "error": str(error),
            "method": "OpenCV image quality heuristics",
        }


# ---------------------------------------------------------------------------
# 10. COMBINED VISUAL ANALYSIS
# ---------------------------------------------------------------------------

def analyze_document_visuals(image: np.ndarray) -> dict:
    """Run all visual checks on a single document page."""

    try:
        normalized = _to_bgr(image)

    except (ValueError, TypeError, cv2.error) as error:
        return {
            "success": False,
            "error": str(error)
        }

    return {
        "success": True,
        "qr": detect_qr(normalized),
        "barcode": detect_barcode(normalized),
        "stamp": detect_stamp_presence(normalized),
        "signature": detect_signature_presence(normalized),
        "image_quality": analyze_image_quality(normalized),
    }
