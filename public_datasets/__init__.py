"""Public dataset integration package for Doxis evaluation pipeline.

This package provides:
- Adapters for FUNSD, SROIE, CORD, MIDV-500, EPHOIE, RVL-CDIP
- A common normalized sample schema
- Evaluation metrics for OCR, extraction, classification, and bounding-box quality
- A configurable download/prepare/evaluate workflow

No dataset is downloaded automatically. All downloads are opt-in and
require explicit user action via the scripts/ commands.
"""
