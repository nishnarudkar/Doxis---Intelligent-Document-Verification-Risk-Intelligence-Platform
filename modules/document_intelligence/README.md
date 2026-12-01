# Document Intelligence module (Developer A)

## Responsibilities

- Accept PDF and image bytes without depending on Streamlit.
- Preserve original page images for downstream visual verification.
- Compute a SHA-256 hash of the original uploaded file.
- Run OCR with PaddleOCR 2.x when available, falling back to Tesseract.
- Classify common document categories using transparent keyword signals.
- Extract labelled fields with rules, which need no model.
- Optionally call a local Ollama text model for structured extraction.
- Validate evidence quotes against OCR text before returning extracted fields.

## Interface

```python
from modules.document_intelligence.pipeline import run_document_intelligence

document, extraction = run_document_intelligence(
    content=uploaded_file.getvalue(),
    filename=uploaded_file.name,
    use_paddle=True,
    use_gpu=False,
    use_llm=True,
)

print(extraction.model_dump(mode="json"))
# document.pages contains original OpenCV BGR images for Developer B.
```

## Local dependencies

- PaddleOCR 2.x and a compatible PaddlePaddle installation are optional but recommended for OCR.
- Tesseract executable is an optional fallback; the Python wrapper alone is not enough.
- Ollama must be running locally and the configured model must already be pulled for LLM extraction.
- The pipeline can run with `use_llm=False` while the local model is being installed.

Do not interpret model confidence as authenticity. Fields with unverified evidence are flagged for review.


## Installing PaddleOCR (optional)

Install a PaddlePaddle CPU or GPU build that matches your Python, operating system and CUDA runtime by following the official PaddlePaddle installation instructions. Then run:

```bash
pip install -r requirements-ocr.txt
```

Do not install a random CUDA wheel: a mismatched PaddlePaddle/CUDA combination can fail at import time. For the first integration run, use `use_gpu=False`; enable GPU only after confirming the installed PaddlePaddle build supports it.
