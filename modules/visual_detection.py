import cv2
import numpy as np

def detect_qr(image):
    detector = cv2.QRCodeDetector()
    data, points, _ = detector.detectAndDecode(image)
    detected = points is not None
    return {
        "detected": bool(detected),
        "data": data if detected else "",
        "decoded": bool(detected and data),
    }

def detect_stamp_presence(image):
    """
    Heuristic red/blue ink indicator. Not a stamp classifier.
    Coloured logos, marks and handwriting can cause false positives.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, np.array([0, 55, 55]), np.array([12, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([165, 55, 55]), np.array([180, 255, 255]))
    blue = cv2.inRange(hsv, np.array([90, 50, 50]), np.array([135, 255, 255]))
    mask = cv2.bitwise_or(cv2.bitwise_or(red1, red2), blue)
    ratio = float(np.count_nonzero(mask)) / float(mask.size)
    return {
        "detected": ratio >= 0.0008,
        "coloured_ink_ratio": round(ratio, 6),
        "method": "red/blue colour heuristic",
    }

def detect_signature_presence(image):
    """
    Very simple ink-mark heuristic in the lower half of a page.
    It does not distinguish signatures from printed text or other marks.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    roi = gray[int(h * 0.50):, :]
    if roi.size == 0:
        return {"detected": False, "method": "lower-page ink heuristic"}
    _, thresh = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_ratio = float(np.count_nonzero(thresh)) / float(thresh.size)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    elongated = 0
    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        if cw >= 35 and ch >= 5 and cw / max(ch, 1) >= 2.0:
            elongated += 1
    detected = ink_ratio > 0.001 and elongated >= 1
    return {
        "detected": bool(detected),
        "lower_region_ink_ratio": round(ink_ratio, 6),
        "elongated_components": int(elongated),
        "method": "lower-page ink heuristic",
    }
