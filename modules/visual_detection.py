import cv2
import numpy as np


# 1. IMAGE VALIDATION AND HELPER FUNCTIONS
 
def _validate_image(image):
    """
    Validate input image.

    Supported formats:
    - Grayscale
    - BGR
    - BGRA
    """

    if image is None:
        raise ValueError("Image is None")

    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array")

    if image.size == 0:
        raise ValueError("Image is empty")

    if len(image.shape) == 2:
        return image

    if len(image.shape) == 3 and image.shape[2] in (3, 4):
        return image

    raise ValueError("Unsupported image format")


def _to_bgr(image):
    """Convert grayscale, BGR or BGRA image into BGR."""

    _validate_image(image)

    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    return image


def _get_bounding_box(points):
    """Convert polygon points into rectangular coordinates."""

    coordinates = np.asarray(points).reshape(-1, 2)

    x_min = int(np.min(coordinates[:, 0]))
    y_min = int(np.min(coordinates[:, 1]))
    x_max = int(np.max(coordinates[:, 0]))
    y_max = int(np.max(coordinates[:, 1]))

    return {
        "x": x_min,
        "y": y_min,
        "width": x_max - x_min,
        "height": y_max - y_min
    }


# 2. QR CODE DETECTION AND DECODING
 
def detect_qr(image):
    """
    Detect and decode one or multiple QR codes.
    """

    try:
        image = _to_bgr(image)

        detector = cv2.QRCodeDetector()

        codes = []

        # Multiple QR detection
        try:
            success, decoded_info, points, _ = (
                detector.detectAndDecodeMulti(image)
            )

            if success and points is not None:

                for index, polygon in enumerate(points):

                    data = (
                        decoded_info[index]
                        if index < len(decoded_info)
                        else ""
                    )

                    box = _get_bounding_box(polygon)

                    codes.append({
                        "data": data,
                        "decoded": bool(data),
                        "bounding_box": box
                    })

        except (cv2.error, AttributeError):
            pass

        # Single QR fallback
        if not codes:

            data, points, _ = detector.detectAndDecode(image)

            if points is not None:

                box = _get_bounding_box(points)

                codes.append({
                    "data": data,
                    "decoded": bool(data),
                    "bounding_box": box
                })

        decoded_codes = [
            item for item in codes
            if item["decoded"]
        ]

        return {
            "detected": bool(codes),
            "decoded": bool(decoded_codes),
            "data": decoded_codes[0]["data"] if decoded_codes else "",
            "count": len(codes),
            "codes": codes,
            "bounding_boxes": [
                item["bounding_box"] for item in codes
            ],
            "method": "OpenCV QRCodeDetector"
        }

    except (ValueError, TypeError, cv2.error) as error:

        return {
            "detected": False,
            "decoded": False,
            "data": "",
            "count": 0,
            "codes": [],
            "bounding_boxes": [],
            "method": "OpenCV QRCodeDetector",
            "error": str(error)
        }


# 3. BARCODE DETECTION AND DECODING
 
def detect_barcode(image):
    """
    Detect and decode supported 1D barcodes.

    Supports different OpenCV return signatures:
    - 3 values
    - 4 values

    Actual barcode format support depends on OpenCV build.
    """

    try:
        image = _to_bgr(image)

        if not hasattr(cv2, "barcode_BarcodeDetector"):
            raise RuntimeError(
                "OpenCV barcode detector is unavailable"
            )

        detector = cv2.barcode_BarcodeDetector()

        result = detector.detectAndDecode(image)

        # Handle different OpenCV API return formats
        if len(result) == 4:

            success, decoded_info, decoded_types, points = result

        elif len(result) == 3:

            success, decoded_info, points = result
            decoded_types = None

        else:

            raise RuntimeError(
                f"Unexpected barcode API response: {len(result)} values"
            )

        codes = []

        if success and points is not None:

            points = np.asarray(points)

            if points.ndim == 2:
                points = points.reshape(1, -1, 2)

            for index, polygon in enumerate(points):

                data = (
                    decoded_info[index]
                    if decoded_info is not None
                    and index < len(decoded_info)
                    else ""
                )

                barcode_type = (
                    decoded_types[index]
                    if decoded_types is not None
                    and index < len(decoded_types)
                    else "unknown"
                )

                box = _get_bounding_box(polygon)

                codes.append({
                    "data": data,
                    "type": str(barcode_type),
                    "decoded": bool(data),
                    "bounding_box": box
                })

        decoded_codes = [
            item for item in codes
            if item["decoded"]
        ]

        return {
            "detected": bool(codes),
            "decoded": bool(decoded_codes),
            "data": decoded_codes[0]["data"] if decoded_codes else "",
            "count": len(codes),
            "codes": codes,
            "bounding_boxes": [
                item["bounding_box"] for item in codes
            ],
            "method": "OpenCV BarcodeDetector"
        }

    except (ValueError, TypeError, cv2.error, RuntimeError) as error:

        return {
            "detected": False,
            "decoded": False,
            "data": "",
            "count": 0,
            "codes": [],
            "bounding_boxes": [],
            "method": "OpenCV BarcodeDetector",
            "error": str(error)
        }



# 4. STAMP PRESENCE DETECTION


def detect_stamp_presence(image):
    """
    Detect red or blue stamp-like coloured regions.

    This is a colour-based heuristic, not stamp authentication.
    """

    try:
        image = _to_bgr(image)

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Red colour ranges
        red_lower_1 = np.array([0, 55, 55])
        red_upper_1 = np.array([12, 255, 255])

        red_lower_2 = np.array([165, 55, 55])
        red_upper_2 = np.array([180, 255, 255])

        # Blue colour range
        blue_lower = np.array([90, 50, 50])
        blue_upper = np.array([135, 255, 255])

        red_mask_1 = cv2.inRange(
            hsv, red_lower_1, red_upper_1
        )

        red_mask_2 = cv2.inRange(
            hsv, red_lower_2, red_upper_2
        )

        blue_mask = cv2.inRange(
            hsv, blue_lower, blue_upper
        )

        red_mask = cv2.bitwise_or(
            red_mask_1, red_mask_2
        )

        combined_mask = cv2.bitwise_or(
            red_mask, blue_mask
        )

        # Remove tiny isolated noise
        kernel = np.ones((3, 3), np.uint8)

        cleaned_mask = cv2.morphologyEx(
            combined_mask,
            cv2.MORPH_OPEN,
            kernel
        )

        coloured_pixels = cv2.countNonZero(cleaned_mask)

        total_pixels = cleaned_mask.size

        ratio = coloured_pixels / total_pixels

        contours, _ = cv2.findContours(
            cleaned_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        significant_regions = [
            contour for contour in contours
            if cv2.contourArea(contour) >= 30
        ]

        detected = (
            ratio >= 0.0008
            and len(significant_regions) > 0
        )

        return {
            "detected": bool(detected),
            "coloured_ink_ratio": round(float(ratio), 6),
            "region_count": len(significant_regions),
            "method": "HSV red/blue colour heuristic"
        }

    except (ValueError, TypeError, cv2.error) as error:

        return {
            "detected": False,
            "coloured_ink_ratio": 0.0,
            "region_count": 0,
            "method": "HSV red/blue colour heuristic",
            "error": str(error)
        }



# 5. SIGNATURE PRESENCE DETECTION

def detect_signature_presence(image):
    """
    Detect signature-like ink patterns in the lower page region.

    This does not verify the identity or authenticity of
    the signature.
    """

    try:
        image = _to_bgr(image)

        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

        height, width = gray.shape

        # Inspect lower 50% of the document
        offset_y = int(height * 0.50)
        roi = gray[offset_y:, :]

        if roi.size == 0:
            raise ValueError("Signature region is empty")

        # Convert dark ink to white foreground
        _, threshold = cv2.threshold(
            roi,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        ink_ratio = (
            cv2.countNonZero(threshold) / threshold.size
        )

        contours, _ = cv2.findContours(
            threshold,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        signature_candidates = []

        for contour in contours:

            x, y, box_width, box_height = (
                cv2.boundingRect(contour)
            )

            aspect_ratio = (
                box_width / max(box_height, 1)
            )

            area = cv2.contourArea(contour)

            if (
                box_width >= 35
                and box_height >= 5
                and aspect_ratio >= 2.0
                and area >= 10
            ):

                signature_candidates.append({
                    "x": int(x),
                    "y": int(y + offset_y),
                    "width": int(box_width),
                    "height": int(box_height)
                })

        detected = (
            ink_ratio > 0.001
            and len(signature_candidates) > 0
        )

        return {
            "detected": bool(detected),
            "lower_region_ink_ratio": round(
                float(ink_ratio), 6
            ),
            "candidate_count": len(signature_candidates),
            "candidates": signature_candidates,
            "method": "Lower-page ink and contour heuristic"
        }

    except (ValueError, TypeError, cv2.error) as error:

        return {
            "detected": False,
            "lower_region_ink_ratio": 0.0,
            "candidate_count": 0,
            "candidates": [],
            "method": "Lower-page ink and contour heuristic",
            "error": str(error)
        }



# 6. IMAGE QUALITY ANALYSIS


def analyze_image_quality(image):
    """
    Analyze basic document image quality.

    Metrics:
    - Resolution
    - Blur / sharpness
    - Brightness
    - Contrast

    Thresholds are initial heuristics, not universal standards.
    """

    try:
        image = _to_bgr(image)

        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

        height, width = gray.shape

        # Blur / sharpness estimation
        blur_score = cv2.Laplacian(
            gray, cv2.CV_64F
        ).var()

        # Brightness estimation
        brightness = float(np.mean(gray))

        # Contrast estimation
        contrast = float(np.std(gray))

        # Initial heuristic classifications
        blur_status = (
            "low_sharpness"
            if blur_score < 100
            else "acceptable"
        )

        brightness_status = (
            "too_dark" if brightness < 60
            else "too_bright" if brightness > 220
            else "acceptable"
        )

        contrast_status = (
            "low_contrast"
            if contrast < 30
            else "acceptable"
        )

        resolution_status = (
            "low_resolution"
            if width < 800 or height < 800
            else "acceptable"
        )

        return {
            "width": int(width),
            "height": int(height),
            "blur_score": round(float(blur_score), 2),
            "brightness": round(brightness, 2),
            "contrast": round(contrast, 2),
            "blur_status": blur_status,
            "brightness_status": brightness_status,
            "contrast_status": contrast_status,
            "resolution_status": resolution_status,
            "method": "OpenCV image quality heuristics"
        }

    except (ValueError, TypeError, cv2.error) as error:

        return {
            "width": 0,
            "height": 0,
            "error": str(error),
            "method": "OpenCV image quality heuristics"
        }
