import cv2
import numpy as np

try:
    import zxingcpp  # optional; OpenCV is used when it is not installed
except ImportError:
    zxingcpp = None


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


# 1b. CODE READING (zxing-cpp)

def _read_codes(image, formats):
    """
    Decode codes with zxing-cpp: the page as rendered, then lightly smoothed.

    Narrow bars are only 2-3 pixels wide at the pipeline resolution. Their
    anti-aliased edges can defeat thresholding, which smoothing repairs, while
    already blurred scans read better unsmoothed.
    """

    for sigma in (0, 0.8, 1.1):
        attempt = cv2.GaussianBlur(image, (0, 0), sigma) if sigma else image
        codes = []
        for found in zxingcpp.read_barcodes(attempt, formats=formats):
            corners = found.position
            points = [
                (c.x, c.y) for c in (
                    corners.top_left, corners.top_right,
                    corners.bottom_right, corners.bottom_left,
                )
            ]
            codes.append({
                "data": found.text,
                "type": found.format.name,
                "decoded": bool(found.text),
                "bounding_box": _get_bounding_box(points),
            })
        if codes:
            return codes
    return []


def _barcode_formats():
    """
    Linear formats with a checksum, plus Code 39.

    ITF is left out: it has no checksum and reads short numbers out of other
    barcodes. A wrong payload is worse than a missed one.
    """

    f = zxingcpp.BarcodeFormat
    wanted = (f.Code128, f.Code39, f.Code93, f.EAN13, f.EAN8, f.UPCA, f.UPCE)
    # zxing-cpp 3 takes a tuple and deprecates "|"; older versions need the combined flags.
    try:
        zxingcpp.read_barcodes(np.full((8, 8), 255, np.uint8), formats=wanted)
        return wanted
    except TypeError:
        combined = wanted[0]
        for fmt in wanted[1:]:
            combined |= fmt
        return combined


def _code_result(codes, method):
    decoded = [c for c in codes if c["decoded"]]
    return {
        "detected": bool(codes),
        "decoded": bool(decoded),
        "data": decoded[0]["data"] if decoded else "",
        "count": len(codes),
        "codes": codes,
        "bounding_boxes": [c["bounding_box"] for c in codes],
        "method": method,
    }


# 2. QR CODE DETECTION AND DECODING
 
def detect_qr(image):
    """
    Detect and decode one or multiple QR codes.
    """

    try:
        image = _to_bgr(image)

        if zxingcpp is not None:
            codes = _read_codes(image, zxingcpp.BarcodeFormat.QRCode)
            if codes:
                return _code_result(codes, "zxing-cpp")

        # OpenCV also reports codes that are present but cannot be decoded.
        detector = cv2.QRCodeDetector()

        codes = []
        multi_error = None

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

        except AttributeError:
            pass
        except cv2.error as error:
            multi_error = str(error)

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

        result = {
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
        if multi_error and not codes:
            result["error"] = multi_error
        return result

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

        if zxingcpp is not None:
            codes = _read_codes(image, _barcode_formats())
            return _code_result(codes, "zxing-cpp")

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


_SIGNATURE_PARAMS = dict(top=.12, w=.045, h=1.6, asp=.7, dmin=.03, dmax=.42, stroke=.55, wander=.07, dom=.45)


def _cc(mask):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return lab, st

def _ink_mask(hsv):
    """Saturated pixels of any ink hue (red, blue, violet, green); not black, grey or paper tint."""
    return ((hsv[..., 1] >= 60) & (hsv[..., 2] >= 40)).astype(np.uint8)

def _stamp_masks(hsv):
    """Coloured ink alone, and coloured ink with dark ink that crosses it counted as part of it.

    A signature drawn across a stamp cuts the coloured outline into pieces; where dark
    ink lies on or right next to coloured ink, it bridges the cut so the outline closes.
    The bridged mask can also glue a stamp to nearby black text, so both are searched.
    """
    colour = _ink_mask(hsv)
    close = lambda m: cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # Any dark ink: where black crosses coloured ink the mix is very dark but still saturated.
    dark = (hsv[..., 2] < 110).astype(np.uint8)
    near = cv2.dilate(colour, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return (close(colour), close(colour | (dark & near))), colour


def _stamp_regions(im):
    """A stamp is one connected coloured outline (ring/box) that encloses other coloured marks.
    Printed coloured words are rows of separate small letters and enclose nothing."""
    return [box for box, _ in _stamps(im)]


def _stamps(im):
    """[(box, hue)] of stamp outlines; hue is the stamp ink's median OpenCV hue (0-179)."""
    h, w = im.shape[:2]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    masks, colour = _stamp_masks(hsv)
    out = []
    for m in masks:
        for box, hue in _outlines(m, colour, hsv, w, h):
            x, y, bw, bh = box  # the same stamp found in both masks is kept once
            if not any(x < a + c and a < x + bw and y < b + d and b < y + bh for (a, b, c, d), _ in out):
                out.append((box, hue))
    return out


def _outlines(m, colour, hsv, w, h):
    lab, st = _cc(m); out = []
    for i in range(1, len(st)):
        x, y, bw, bh, area = st[i]
        if min(bw, bh) < 0.012 * w or max(bw, bh) < 0.05 * w or bw > 0.5 * w or bh > 0.35 * h or max(bw, bh) > 8 * min(bw, bh):
            continue
        comp = (lab[y:y+bh, x:x+bw] == i).astype(np.uint8)
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea); inside = cv2.contourArea(c); rect = cv2.minAreaRect(c)
        ra = max(1.0, rect[1][0] * rect[1][1])
        if inside < 0.6 * ra or area > 0.65 * inside:  # outline of a filled shape, not a blob or a letter
            continue
        fill = np.zeros_like(comp); cv2.drawContours(fill, [c], -1, 1, -1)
        roi = lab[y:y+bh, x:x+bw]
        ids = np.unique(roi[(fill > 0) & (roi > 0) & (roi != i)])
        marks = [j for j in ids if st[j][4] >= max(4, area / 2000)]
        hollow = inside - area
        if len(marks) >= 3 and hollow > 0.3 * inside:
            ink = (comp > 0) & (colour[y:y+bh, x:x+bw] > 0)
            hue = int(np.median(hsv[y:y+bh, x:x+bw, 0][ink])) if ink.any() else -1
            out.append(((int(x), int(y), int(bw), int(bh)), hue))
    return out


def _stamp_colour_pixels(im, stamps):
    """Pixels inside each stamp's box that have that stamp's ink colour."""
    out = np.zeros(im.shape[:2], np.uint8)
    if not stamps:
        return out
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); coloured = _ink_mask(hsv) > 0
    for (x, y, bw, bh), hue in stamps:
        if hue < 0:
            continue
        box = (slice(max(0, y - 4), y + bh + 4), slice(max(0, x - 4), x + bw + 4))
        diff = np.abs(hsv[box][..., 0].astype(int) - hue)
        same = coloured[box] & (np.minimum(diff, 180 - diff) <= 12)  # hue is circular
        out[box] |= same.astype(np.uint8)
    # Anti-aliased edges of the stamp ink are paler and less saturated.
    return cv2.dilate(out, np.ones((3, 3), np.uint8))

def _lines(b, w):
    k = max(25, w // 14)
    return cv2.bitwise_or(cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((1, k), np.uint8)), cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((k, 1), np.uint8)))

def _signature_regions(im, stamps=()):
    """Connected strokes clearly larger than the page's text, sparse, and irregular.

    stamps: [(box, hue)] from _stamps. Only ink of each stamp's own colour inside its box
    is ignored, so a signature written across a stamp is kept.
    """
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); H, W = g.shape
    s = 1000.0 / W
    small = lambda a, mode: cv2.resize(a, None, fx=s, fy=s, interpolation=mode)
    g = small(g, cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    stamp_ink = small(_stamp_colour_pixels(im, stamps), cv2.INTER_NEAREST)
    H, W = g.shape
    b = (g < min(170, cv2.threshold(g, 0, 255, cv2.THRESH_OTSU)[0] + 20)).astype(np.uint8) & (1 - stamp_ink)
    ln = cv2.dilate(_lines(b, W), np.ones((3, 3), np.uint8)); nb = b & ~ln & 1
    raw = nb.copy()
    # Rejoin strokes cut by removed rules or removed stamp ink, but only where something was removed.
    gaps = (ln > 0) | (cv2.dilate(stamp_ink, np.ones((3, 3), np.uint8)) > 0)
    nb = nb | (cv2.morphologyEx(nb, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8)) & gaps)
    nb = nb.astype(np.uint8)
    lab, st = _cc(nb); hs = [a[3] for a in st[1:] if 6 <= a[3] <= 40 and 3 <= a[2] <= 60]
    th = float(np.median(hs)) if hs else 14.0
    out = []
    for i in range(1, len(st)):
        x, y, bw, bh, area = st[i]
        if y + bh / 2 < _SIGNATURE_PARAMS['top'] * H or bw < _SIGNATURE_PARAMS['w'] * W or bh < _SIGNATURE_PARAMS['h'] * th or bw > .6 * W or bh > .2 * H or bw < _SIGNATURE_PARAMS['asp'] * bh: continue
        if x < .03 * W or x + bw > .97 * W or y + bh > .985 * H: continue
        comp = (lab[y:y+bh, x:x+bw] == i).astype(np.uint8)
        sub = _cc(comp & raw[y:y+bh, x:x+bw])[1][1:]
        # One connected stroke must dominate; glued-together printed letters do not have one.
        if not len(sub) or max(q[2] for q in sub) < _SIGNATURE_PARAMS['dom'] * bw or max(q[3] for q in sub) < 1.3 * th: continue
        d = area / (bw * bh)
        if not _SIGNATURE_PARAMS['dmin'] <= d <= _SIGNATURE_PARAMS['dmax']: continue
        dt = cv2.distanceTransform(np.pad(comp, 1), cv2.DIST_L2, 3)
        stroke = 2 * float(np.percentile(dt[dt > 0], 90))
        if stroke > _SIGNATURE_PARAMS['stroke'] * th: continue
        cols = np.array([np.mean(np.flatnonzero(c)) for c in comp.T if c.any()])  # centre line
        fit = cols - np.polyval(np.polyfit(np.arange(len(cols)), cols, 1), np.arange(len(cols)))
        if np.std(fit) < _SIGNATURE_PARAMS['wander'] * bh: continue  # text and rules run straight
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cs, key=cv2.contourArea)
        if cv2.contourArea(c) > .85 * bw * bh: continue  # frame
        out.append((int(x/s), int(y/s), int(bw/s), int(bh/s)))
    return out

def detect_stamp_presence(image):
    """
    Detect stamp-like marks: a coloured outline enclosing coloured marks.

    Visual presence heuristic, not stamp authentication. Unframed, broken or
    black stamps are missed.
    """

    try:
        image = _to_bgr(image)
        regions = _stamp_regions(image)
        ink = _ink_mask(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
        return {
            "detected": bool(regions),
            "coloured_ink_ratio": round(float(ink.mean()), 6),
            "region_count": len(regions),
            "candidates": [dict(zip(("x", "y", "width", "height"), r)) for r in regions],
            "method": "Coloured outline geometry heuristic",
        }

    except (ValueError, TypeError, cv2.error) as error:
        return {"detected": False, "coloured_ink_ratio": 0.0, "region_count": 0, "candidates": [],
                "method": "Coloured outline geometry heuristic", "error": str(error)}


def detect_signature_presence(image):
    """
    Detect signature-like strokes: one connected, irregular, sparse stroke group
    clearly larger than the printed text.

    This does not verify the identity or authenticity of the signature.
    """

    try:
        image = _to_bgr(image)
        regions = _signature_regions(image, _stamps(image))
        return {
            "detected": bool(regions),
            "candidate_count": len(regions),
            "candidates": [dict(zip(("x", "y", "width", "height"), r)) for r in regions],
            "method": "Connected stroke geometry heuristic",
        }

    except (ValueError, TypeError, cv2.error) as error:
        return {"detected": False, "candidate_count": 0, "candidates": [],
                "method": "Connected stroke geometry heuristic", "error": str(error)}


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
