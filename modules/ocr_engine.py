import cv2
from modules.image_preprocessing import preprocess_for_ocr

def extract_text_from_image(image):
    """Use Tesseract if installed; return a clear status if unavailable."""
    processed = preprocess_for_ocr(image)
    try:
        import pytesseract
        text = pytesseract.image_to_string(processed, config="--psm 6")
        return text.strip(), "available"
    except ImportError:
        return "", "pytesseract package not installed"
    except Exception as exc:
        # Common cause: Tesseract executable is not installed/on PATH.
        return "", f"Tesseract unavailable or failed: {exc}"
