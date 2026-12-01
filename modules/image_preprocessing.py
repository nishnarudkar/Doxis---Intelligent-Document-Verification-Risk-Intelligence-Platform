import cv2

def preprocess_for_ocr(image):
    """Conservative OCR variant. Keep the original image unchanged."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Mild denoising; avoid aggressive thresholding that can destroy stamps/signatures.
    denoised = cv2.fastNlMeansDenoising(gray, None, h=8, templateWindowSize=7, searchWindowSize=21)
    return denoised
