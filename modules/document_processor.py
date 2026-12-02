from pathlib import Path
import pymupdf
import numpy as np
import cv2
from PIL import Image
import io

SUPPORTED_IMAGES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

def _pil_to_bgr(pil_image):
    rgb = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def process_uploaded_document(uploaded_file, dpi=220):
    """Return a list of page images (OpenCV BGR arrays)."""
    filename = uploaded_file.name
    suffix = Path(filename).suffix.lower()
    raw = uploaded_file.getvalue()
    pages = []

    if suffix == ".pdf":
        pdf = pymupdf.open(stream=raw, filetype="pdf")
        if len(pdf) == 0:
            raise ValueError("The PDF contains no pages.")
        for page_index in range(len(pdf)):
            page = pdf.load_page(page_index)
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            pil = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            pages.append({"image": _pil_to_bgr(pil), "source": "pdf_render"})
        pdf.close()
    elif suffix in SUPPORTED_IMAGES:
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
        # Multi-frame TIFFs are handled one frame at a time where supported.
        try:
            n_frames = getattr(Image.open(io.BytesIO(raw)), "n_frames", 1)
        except Exception:
            n_frames = 1
        im = Image.open(io.BytesIO(raw))
        for frame_idx in range(n_frames):
            try:
                im.seek(frame_idx)
            except EOFError:
                break
            pages.append({"image": _pil_to_bgr(im.copy()), "source": "image"})
    else:
        raise ValueError(f"Unsupported file extension: {suffix}")

    if not pages:
        raise ValueError("No readable pages were found.")
    return {"filename": filename, "page_count": len(pages), "pages": pages}
