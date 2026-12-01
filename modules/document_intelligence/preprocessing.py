"""OCR preprocessing; always retain original page images for visual verification."""

import cv2
import numpy as np


def preprocess_page(image: np.ndarray) -> tuple[np.ndarray, list[str]]:
    if image is None or image.size == 0:
        raise ValueError("Cannot preprocess an empty page image.")
    if image.ndim == 2:
        gray = image
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=8, templateWindowSize=7, searchWindowSize=21)
    return denoised, ["grayscale", "mild_nl_means_denoising"]
