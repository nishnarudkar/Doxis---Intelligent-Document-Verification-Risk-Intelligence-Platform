"""Central application settings. Keep secrets out of this file and Git."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DOCUMENTS_DIR = PROJECT_ROOT / "sample_documents"
REPORTS_DIR = PROJECT_ROOT / "reports"
TEMP_DIR = PROJECT_ROOT / "temp"

SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
MAX_UPLOAD_MB = 20
MAX_PAGES = 30
MAX_PAGE_PIXELS = 60_000_000  # about 600 dpi A4 (35 MP) with headroom
OLLAMA_BASE_URL = "http://localhost:11434"
# Environment variable lets a machine use a model it already has, without code changes.
OLLAMA_TEXT_MODEL = os.environ.get("DOXIS_OLLAMA_MODEL", "qwen2.5:7b")
