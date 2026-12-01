
"""
DOXIS - SYNTHETIC INVOICE DATASET GENERATOR
============================================

Purpose:
Generate 300 controlled synthetic invoice PDFs for testing
the Doxis Document Verification and Risk Intelligence Platform.

Features:
1. Synthetic invoice PDF generation
2. QR code generation with JSON payload
3. Code128 barcode generation
4. Synthetic red stamp generation
5. Synthetic handwritten-style signature generation
6. Missing / unreadable / mismatched test scenarios
7. PDF metadata variations
8. Mock OCR extraction records
9. Ground-truth labels
10. SHA256 document integrity checks
11. Dataset manifest and generation report

IMPORTANT:
- All documents are synthetic.
- This dataset does not represent real customer documents.
- Ground truth describes intended test conditions.
- Actual detector performance must be tested separately.
- Stamp/signature detection does not establish authenticity.
"""

from __future__ import annotations

import io
import json
import hashlib
import random

from pathlib import Path
from datetime import date, timedelta
from collections import Counter

import cv2
import pymupdf

from PIL import Image, ImageDraw, ImageFont
from barcode import Code128
from barcode.writer import ImageWriter


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
SAMPLES_DIR = DATA_DIR / "test_samples"
MOCK_DIR = DATA_DIR / "mock_extraction"

GROUND_TRUTH_PATH = DATA_DIR / "ground_truth.json"
MOCK_PATH = MOCK_DIR / "mock_extraction.json"
MANIFEST_PATH = DATA_DIR / "dataset_manifest.json"
REPORT_PATH = DATA_DIR / "generation_report.txt"

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

DATASET_NAME = "Doxis Synthetic Invoice Verification Dataset"
DATASET_VERSION = "1.0.0"

EXPECTED_TOTAL = 300

CATEGORY_COUNTS = {
    "valid": 80,
    "qr_missing": 35,
    "qr_mismatch": 35,
    "barcode_missing": 25,
    "stamp_missing": 30,
    "signature_missing": 30,
    "metadata_anomalies": 25,
    "field_inconsistencies": 25,
    "multiple_issues": 15,
}

PAGE_WIDTH = 595
PAGE_HEIGHT = 842

COMPANY_NAME = "DOXIS SAMPLE BUSINESS SOLUTIONS"
COMPANY_ADDRESS = "Test Business Park, New Delhi, India"
COMPANY_EMAIL = "test@example.invalid"

FOOTER_TEXT = (
    "SYNTHETIC TEST DOCUMENT - "
    "NOT A VALID COMMERCIAL INVOICE"
)


# ============================================================
# 2. CONFIGURATION VALIDATION
# ============================================================

def validate_configuration():
    """Validate category counts and installed libraries."""

    total = sum(CATEGORY_COUNTS.values())

    if total != EXPECTED_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL} documents, "
            f"but category configuration contains {total}."
        )

    required_modules = [
        cv2,
        pymupdf,
    ]

    if not hasattr(cv2, "QRCodeEncoder_create"):
        raise RuntimeError("OpenCV QR encoder is unavailable.")

    if not hasattr(cv2, "QRCodeDetector"):
        raise RuntimeError("OpenCV QR detector is unavailable.")

    if not hasattr(cv2, "barcode_BarcodeDetector"):
        print(
            "WARNING: OpenCV barcode detector is unavailable. "
            "Barcode generation will still be attempted."
        )

    print("Configuration validation passed.")


# ============================================================
# 3. OUTPUT DIRECTORY PREPARATION
# ============================================================

def prepare_output_directories():
    """
    Create output directories.

    Safety:
    - Does not overwrite existing PDFs.
    - Does not overwrite existing JSON output files.
    """

    if SAMPLES_DIR.exists():
        existing_pdfs = list(
            SAMPLES_DIR.rglob("*.pdf")
        )

        if existing_pdfs:
            raise FileExistsError(
                f"\nSTOP: Existing PDF files found: "
                f"{len(existing_pdfs)}\n"
                f"Directory: {SAMPLES_DIR}\n"
                "Back up or inspect the existing dataset first."
            )

    existing_outputs = [
        GROUND_TRUTH_PATH,
        MOCK_PATH,
        MANIFEST_PATH,
        REPORT_PATH,
    ]

    for path in existing_outputs:
        if path.exists():
            raise FileExistsError(
                f"\nSTOP: Output file already exists:\n{path}\n"
                "Back up the existing file before regeneration."
            )

    for category in CATEGORY_COUNTS:
        (SAMPLES_DIR / category).mkdir(
            parents=True,
            exist_ok=True,
        )

    MOCK_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Output directories prepared.")


# ============================================================
# 4. IMAGE UTILITIES
# ============================================================

def png_bytes_from_array(array):
    """Convert an OpenCV image array into PNG bytes."""

    success, encoded = cv2.imencode(
        ".png",
        array,
    )

    if not success:
        raise RuntimeError("PNG image encoding failed.")

    return encoded.tobytes()


def get_font(size):
    """Load a font with fallback support."""

    candidates = [
        "arial.ttf",
        "DejaVuSans.ttf",
        "LiberationSans-Regular.ttf",
    ]

    for font_name in candidates:
        try:
            return ImageFont.truetype(
                font_name,
                size,
            )
        except OSError:
            continue

    return ImageFont.load_default()


# ============================================================
# 5. QR CODE GENERATION
# ============================================================

def generate_qr(payload):
    """
    Generate QR code containing structured invoice JSON.

    Payload example:
    {
        "document_id": "INV-0001",
        "date": "2026-01-02",
        "amount": 1627.45,
        "currency": "INR"
    }
    """

    payload_text = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    encoder = cv2.QRCodeEncoder_create()

    qr = encoder.encode(payload_text)

    qr = cv2.resize(
        qr,
        None,
        fx=7,
        fy=7,
        interpolation=cv2.INTER_NEAREST,
    )

    # Add white quiet zone.
    qr = cv2.copyMakeBorder(
        qr,
        28,
        28,
        28,
        28,
        cv2.BORDER_CONSTANT,
        value=255,
    )

    return png_bytes_from_array(qr)


# ============================================================
# 6. CODE128 BARCODE GENERATION
# ============================================================

def generate_barcode(document_id):
    """Generate Code128 barcode for invoice ID."""

    buffer = io.BytesIO()

    barcode_value = document_id.replace("-", "")

    Code128(
        barcode_value,
        writer=ImageWriter(),
    ).write(
        buffer,
        options={
            "module_width": 0.25,
            "module_height": 18,
            "font_size": 10,
            "text_distance": 4,
            "quiet_zone": 5,
            "write_text": True,
        },
    )

    return buffer.getvalue()


# ============================================================
# 7. STAMP GENERATION
# ============================================================

def generate_stamp(clear=True):
    """
    Generate a synthetic circular red stamp.

    clear=True:
        Strong red ink.

    clear=False:
        Pale low-opacity red ink.
    """

    image = Image.new(
        "RGBA",
        (360, 220),
        (255, 255, 255, 0),
    )

    draw = ImageDraw.Draw(image)

    if clear:
        color = (190, 20, 35, 255)
    else:
        color = (190, 50, 60, 75)

    draw.ellipse(
        (12, 12, 348, 208),
        outline=color,
        width=7,
    )

    draw.ellipse(
        (25, 25, 335, 195),
        outline=color,
        width=3,
    )

    draw.text(
        (85, 75),
        "AUTHORIZED",
        font=get_font(25),
        fill=color,
    )

    draw.text(
        (105, 115),
        "TEST SAMPLE",
        font=get_font(20),
        fill=color,
    )

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="PNG",
    )

    return buffer.getvalue()


# ============================================================
# 8. SIGNATURE GENERATION
# ============================================================

def generate_signature(clear=True):
    """
    Generate synthetic handwritten-style signature strokes.

    This is a visual test sample, not a real person's signature.
    """

    image = Image.new(
        "RGBA",
        (430, 125),
        (255, 255, 255, 0),
    )

    draw = ImageDraw.Draw(image)

    if clear:
        color = (20, 20, 30, 255)
    else:
        color = (100, 100, 100, 80)

    points = [
        (10, 88),
        (45, 45),
        (70, 90),
        (105, 32),
        (130, 82),
        (165, 50),
        (190, 90),
        (225, 35),
        (255, 76),
        (285, 55),
        (320, 85),
        (350, 40),
        (410, 65),
    ]

    draw.line(
        points,
        fill=color,
        width=5,
        joint="curve",
    )

    draw.line(
        [(35, 105), (380, 100)],
        fill=color,
        width=2,
    )

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="PNG",
    )

    return buffer.getvalue()


# ============================================================
# 9. CATEGORY SCENARIO GENERATION
# ============================================================

def create_scenario(category, index):
    """
    Define intentional issues for each category.

    index is zero-based within the category.
    """

    flags = {
        "qr_present": True,
        "qr_readable": True,

        "barcode_present": True,
        "barcode_readable": True,

        "stamp_present": True,
        "stamp_clear": True,

        "signature_present": True,
        "signature_clear": True,
    }

    metadata_anomaly = False
    printed_field_issue = None
    qr_mismatch = False

    issues = []

    if category == "valid":
        pass

    elif category == "qr_missing":

        if index < 25:
            flags["qr_present"] = False
            issues.append("QR_MISSING")

        else:
            flags["qr_readable"] = False
            issues.append("QR_UNREADABLE")

    elif category == "qr_mismatch":

        qr_mismatch = True
        issues.append("QR_PRINTED_DATA_MISMATCH")

    elif category == "barcode_missing":

        if index < 18:
            flags["barcode_present"] = False
            issues.append("BARCODE_MISSING")

        else:
            flags["barcode_readable"] = False
            issues.append("BARCODE_UNREADABLE")

    elif category == "stamp_missing":

        if index < 20:
            flags["stamp_present"] = False
            issues.append("STAMP_MISSING")

        else:
            flags["stamp_clear"] = False
            issues.append("STAMP_UNCLEAR")

    elif category == "signature_missing":

        if index < 20:
            flags["signature_present"] = False
            issues.append("SIGNATURE_MISSING")

        else:
            flags["signature_clear"] = False
            issues.append("SIGNATURE_UNCLEAR")

    elif category == "metadata_anomalies":

        metadata_anomaly = True
        issues.append("UNUSUAL_PDF_METADATA")

    elif category == "field_inconsistencies":

        field_types = [
            "amount",
            "date",
            "document_id",
        ]

        printed_field_issue = field_types[index % 3]

        issues.append(
            f"PRINTED_{printed_field_issue.upper()}_INCONSISTENCY"
        )

    elif category == "multiple_issues":

        flags["qr_present"] = False
        flags["stamp_present"] = False
        flags["signature_clear"] = False

        metadata_anomaly = True

        issues.extend([
            "QR_MISSING",
            "STAMP_MISSING",
            "SIGNATURE_UNCLEAR",
            "UNUSUAL_PDF_METADATA",
        ])

    return {
        "flags": flags,
        "metadata_anomaly": metadata_anomaly,
        "printed_field_issue": printed_field_issue,
        "qr_mismatch": qr_mismatch,
        "issues": issues,
    }


# ============================================================
# 10. INVOICE FIELD GENERATION
# ============================================================

def create_invoice_fields(sequence):
    """Generate canonical invoice information."""

    document_id = f"INV-{sequence:04d}"

    invoice_date = (
        date(2026, 1, 1)
        + timedelta(days=sequence)
    ).isoformat()

    amount = round(
        1500 + sequence * 127.45,
        2,
    )

    return {
        "document_id": document_id,
        "date": invoice_date,
        "amount": amount,
        "currency": "INR",
    }


def create_printed_fields(canonical, scenario):
    """Create printed invoice values."""

    printed = dict(canonical)

    issue_type = scenario["printed_field_issue"]

    if issue_type == "amount":

        printed["amount"] = round(
            canonical["amount"] + 750.00,
            2,
        )

    elif issue_type == "date":

        # Deliberately invalid date.
        printed["date"] = "2026-15-45"

    elif issue_type == "document_id":

        printed["document_id"] = (
            "DIFFERENT-" + canonical["document_id"]
        )

    return printed


def create_qr_fields(canonical, scenario):
    """Create QR payload values."""

    qr_fields = dict(canonical)

    if scenario["qr_mismatch"]:

        qr_fields["amount"] = round(
            canonical["amount"] + 999.00,
            2,
        )

    return qr_fields


# ============================================================
# 11. PDF METADATA
# ============================================================

def create_pdf_metadata(document_id, metadata_anomaly):
    """
    Generate normal or unusual PDF metadata.

    Unusual metadata is a review indicator, not proof of fraud.
    """

    metadata = {
        "title": f"Synthetic Invoice {document_id}",
        "author": COMPANY_NAME,
        "subject": "Synthetic invoice verification test",
        "keywords": "Doxis, synthetic, invoice, test",
        "creator": "Doxis Synthetic Generator",
        "producer": "PyMuPDF",
        "creationDate": "D:20261201120000",
        "modDate": "D:20261201120000",
        "trapped": "",
    }

    if metadata_anomaly:

        metadata.update({
            "author": "UNKNOWN",
            "creator": "UNRECOGNIZED-APPLICATION",
            "producer": "UNKNOWN-PDF-PRODUCER",
            "creationDate": "D:20351231235959",
            "modDate": "D:19990101000000",
        })

    return metadata


# ============================================================
# 12. PDF GENERATION
# ============================================================

def draw_pdf(
    document_id,
    canonical,
    printed,
    qr_fields,
    scenario,
    output_path,
):
    """Generate one synthetic invoice PDF."""

    flags = scenario["flags"]

    document = pymupdf.open()

    page = document.new_page(
        width=PAGE_WIDTH,
        height=PAGE_HEIGHT,
    )

    # --------------------------------------------------------
    # COMPANY HEADER
    # --------------------------------------------------------

    page.insert_text(
        (42, 45),
        COMPANY_NAME,
        fontsize=17,
        fontname="helv",
    )

    page.insert_text(
        (42, 65),
        COMPANY_ADDRESS,
        fontsize=9,
    )

    page.insert_text(
        (42, 80),
        COMPANY_EMAIL,
        fontsize=9,
    )

    page.draw_line(
        (42, 95),
        (553, 95),
        width=1.2,
    )

    page.insert_text(
        (42, 135),
        "TAX INVOICE",
        fontsize=22,
        fontname="helv",
    )

    # --------------------------------------------------------
    # INVOICE DETAILS
    # --------------------------------------------------------

    page.insert_text(
        (42, 175),
        f"Invoice ID: {printed['document_id']}",
        fontsize=11,
    )

    page.insert_text(
        (42, 200),
        f"Invoice Date: {printed['date']}",
        fontsize=11,
    )

    page.insert_text(
        (42, 225),
        f"Customer: Test Customer {document_id[-4:]}",
        fontsize=11,
    )

    page.insert_text(
        (42, 250),
        f"Test Reference: {document_id}",
        fontsize=9,
    )

    # --------------------------------------------------------
    # QR CODE
    # --------------------------------------------------------

    page.insert_text(
        (410, 120),
        "QR VERIFICATION",
        fontsize=9,
    )

    if flags["qr_present"]:

        qr_image = generate_qr(qr_fields)

        page.insert_image(
            pymupdf.Rect(
                420,
                140,
                535,
                255,
            ),
            stream=qr_image,
        )

        if not flags["qr_readable"]:

            # Deliberately obscure the QR code.
            # Detector performance will be tested separately.
            page.draw_rect(
                pymupdf.Rect(
                    445,
                    165,
                    510,
                    230,
                ),
                color=None,
                fill=(1, 1, 1),
                overlay=True,
            )

    # --------------------------------------------------------
    # INVOICE TABLE
    # --------------------------------------------------------

    page.draw_rect(
        pymupdf.Rect(
            42,
            300,
            553,
            350,
        ),
        width=1,
    )

    page.insert_text(
        (55, 330),
        "DESCRIPTION",
        fontsize=10,
    )

    page.insert_text(
        (340, 330),
        "QTY",
        fontsize=10,
    )

    page.insert_text(
        (455, 330),
        "AMOUNT",
        fontsize=10,
    )

    page.draw_rect(
        pymupdf.Rect(
            42,
            350,
            553,
            405,
        ),
        width=0.8,
    )

    page.insert_text(
        (55, 382),
        "Professional Services",
        fontsize=10,
    )

    page.insert_text(
        (350, 382),
        "1",
        fontsize=10,
    )

    page.insert_text(
        (455, 382),
        f"{printed['currency']} {printed['amount']:,.2f}",
        fontsize=10,
    )

    page.insert_text(
        (355, 445),
        f"GRAND TOTAL: {printed['currency']} "
        f"{printed['amount']:,.2f}",
        fontsize=12,
    )

    # --------------------------------------------------------
    # BARCODE
    # --------------------------------------------------------

    page.insert_text(
        (42, 495),
        "DOCUMENT BARCODE",
        fontsize=9,
    )

    if flags["barcode_present"]:

        barcode_image = generate_barcode(
            canonical["document_id"]
        )

        page.insert_image(
            pymupdf.Rect(
                42,
                510,
                315,
                595,
            ),
            stream=barcode_image,
        )

        if not flags["barcode_readable"]:

            page.draw_rect(
                pymupdf.Rect(
                    100,
                    520,
                    265,
                    575,
                ),
                color=None,
                fill=(1, 1, 1),
                overlay=True,
            )

    # --------------------------------------------------------
    # STAMP
    # --------------------------------------------------------

    page.insert_text(
        (375, 495),
        "AUTHORIZED STAMP",
        fontsize=9,
    )

    if flags["stamp_present"]:

        stamp_image = generate_stamp(
            clear=flags["stamp_clear"]
        )

        page.insert_image(
            pymupdf.Rect(
                370,
                510,
                550,
                620,
            ),
            stream=stamp_image,
        )

    # --------------------------------------------------------
    # SIGNATURE
    # --------------------------------------------------------

    page.insert_text(
        (42, 655),
        "AUTHORIZED SIGNATURE",
        fontsize=9,
    )

    if flags["signature_present"]:

        signature_image = generate_signature(
            clear=flags["signature_clear"]
        )

        page.insert_image(
            pymupdf.Rect(
                42,
                665,
                310,
                745,
            ),
            stream=signature_image,
        )

    # --------------------------------------------------------
    # FOOTER
    # --------------------------------------------------------

    page.draw_line(
        (42, 770),
        (553, 770),
        width=0.8,
    )

    page.insert_text(
        (42, 790),
        FOOTER_TEXT,
        fontsize=8,
    )

    page.insert_text(
        (42, 810),
        f"Test Reference: {document_id}",
        fontsize=8,
    )

    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    metadata = create_pdf_metadata(
        document_id,
        scenario["metadata_anomaly"],
    )

    document.set_metadata(metadata)

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    document.save(
        str(output_path),
        garbage=4,
        deflate=True,
    )

    document.close()


# ============================================================
# 13. GROUND TRUTH RECORD
# ============================================================

def create_ground_truth_record(
    document_id,
    category,
    output_path,
    canonical,
    printed,
    qr_fields,
    scenario,
):
    """Create ground-truth information for one PDF."""

    flags = scenario["flags"]

    return {
        "document_id": document_id,

        "category": category,

        "file": output_path.relative_to(
            PROJECT_ROOT
        ).as_posix(),

        "synthetic": True,

        "canonical_fields": canonical,

        "printed_fields": printed,

        "qr_fields": (
            qr_fields
            if flags["qr_present"]
            else None
        ),

        "barcode_expected_value": (
            canonical["document_id"].replace("-", "")
        ),

        "expected": {
            "qr_present": flags["qr_present"],

            "qr_readable": (
                flags["qr_readable"]
                if flags["qr_present"]
                else None
            ),

            "barcode_present": flags["barcode_present"],

            "barcode_readable": (
                flags["barcode_readable"]
                if flags["barcode_present"]
                else None
            ),

            "stamp_present": flags["stamp_present"],

            "stamp_clear": (
                flags["stamp_clear"]
                if flags["stamp_present"]
                else None
            ),

            "signature_present": flags["signature_present"],

            "signature_clear": (
                flags["signature_clear"]
                if flags["signature_present"]
                else None
            ),

            "metadata_anomaly": scenario["metadata_anomaly"],
        },

        "intentional_issues": scenario["issues"],

        "expected_review": (
            "normal_review"
            if not scenario["issues"]
            else "requires_manual_review"
        ),

        "risk_probability": None,

        "authenticity_verdict": None,
    }


# ============================================================
# 14. MOCK OCR EXTRACTION
# ============================================================

def create_mock_extraction_record(
    document_id,
    output_path,
    printed,
):
    """
    Create mock OCR output.

    Mock extraction reflects printed invoice information.
    This allows validation testing without waiting for OCR.
    """

    return {
        "document_id": document_id,

        "file": output_path.relative_to(
            PROJECT_ROOT
        ).as_posix(),

        "document_type": "invoice",

        "extracted_fields": {
            "document_id": {
                "value": printed["document_id"],
                "confidence": 0.96,
            },

            "date": {
                "value": printed["date"],
                "confidence": 0.94,
            },

            "amount": {
                "value": printed["amount"],
                "confidence": 0.97,
            },

            "currency": {
                "value": printed["currency"],
                "confidence": 0.99,
            },
        },

        "extraction_source": "synthetic_mock_ocr",
    }


# ============================================================
# 15. SHA256 INTEGRITY
# ============================================================

def calculate_sha256(file_path):
    """Calculate SHA256 hash of a generated PDF."""

    digest = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# 16. PDF VALIDATION
# ============================================================

def validate_generated_pdf(file_path):
    """Check generated PDF readability and basic structure."""

    with pymupdf.open(str(file_path)) as document:

        if document.page_count != 1:
            raise RuntimeError(
                f"Unexpected page count: {file_path}"
            )

        page_text = document[0].get_text()

        if FOOTER_TEXT not in page_text:
            raise RuntimeError(
                f"Synthetic footer missing: {file_path}"
            )

        if "TAX INVOICE" not in page_text:
            raise RuntimeError(
                f"Invoice heading missing: {file_path}"
            )

    return True


def validate_dataset(ground_truth, mock_records):
    """Validate generated document counts and PDF files."""

    if len(ground_truth) != EXPECTED_TOTAL:
        raise RuntimeError(
            f"Ground truth count mismatch: {len(ground_truth)}"
        )

    if len(mock_records) != EXPECTED_TOTAL:
        raise RuntimeError(
            f"Mock extraction count mismatch: {len(mock_records)}"
        )

    actual_counts = Counter(
        record["category"]
        for record in ground_truth
    )

    for category, expected_count in CATEGORY_COUNTS.items():

        actual = actual_counts.get(category, 0)

        if actual != expected_count:
            raise RuntimeError(
                f"{category}: expected {expected_count}, got {actual}"
            )

    document_ids = [
        record["document_id"]
        for record in ground_truth
    ]

    if len(document_ids) != len(set(document_ids)):
        raise RuntimeError("Duplicate document IDs found.")

    for record in ground_truth:

        file_path = PROJECT_ROOT / record["file"]

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        validate_generated_pdf(file_path)

    print("PDF integrity checks passed.")
    print("Unique document ID checks passed.")
    print("Category count checks passed.")


# ============================================================
# 17. SAVE JSON FILES
# ============================================================

def save_json(file_path, data):
    """Save formatted UTF-8 JSON."""

    with open(
        file_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


# ============================================================
# 18. DATASET MANIFEST
# ============================================================

def save_manifest():
    """Save dataset configuration and output information."""

    manifest = {
        "dataset_name": DATASET_NAME,

        "version": DATASET_VERSION,

        "total_documents": EXPECTED_TOTAL,

        "synthetic_only": True,

        "random_seed": RANDOM_SEED,

        "document_type": "invoice",

        "categories": CATEGORY_COUNTS,

        "outputs": {
            "pdf_directory": "data/test_samples/",

            "ground_truth": "data/ground_truth.json",

            "mock_extraction": (
                "data/mock_extraction/mock_extraction.json"
            ),

            "generation_report": (
                "data/generation_report.txt"
            ),
        },

        "integrity_checks": {
            "unique_document_ids": True,

            "pdf_open_check": True,

            "page_count_check": True,

            "ground_truth_count_check": True,

            "sha256_per_pdf": True,
        },

        "important_notes": [
            "All documents are synthetic.",
            "Ground truth represents intended test conditions.",
            "Actual detection results must be measured separately.",
            "Metadata anomalies are not proof of fraud.",
            "Stamp detection does not prove stamp authenticity.",
            "Signature detection does not verify signer identity.",
            "Unreadable labels require detector-level validation.",
        ],
    }

    save_json(
        MANIFEST_PATH,
        manifest,
    )


# ============================================================
# 19. GENERATION REPORT
# ============================================================

def save_report(ground_truth):
    """Create a readable dataset summary."""

    lines = [
        "=" * 65,
        DATASET_NAME,
        "=" * 65,
        "",
        f"Version: {DATASET_VERSION}",
        f"Total documents: {len(ground_truth)}",
        "Document type: Synthetic invoice",
        "",
        "CATEGORY DISTRIBUTION",
        "-" * 65,
    ]

    for category, count in CATEGORY_COUNTS.items():

        lines.append(
            f"{category:32} {count:5}"
        )

    lines.extend([
        "-" * 65,
        f"{'TOTAL':32} {len(ground_truth):5}",
        "",
        "OUTPUT FILES",
        "-" * 65,
        "data/test_samples/",
        "data/ground_truth.json",
        "data/mock_extraction/mock_extraction.json",
        "data/dataset_manifest.json",
        "data/generation_report.txt",
        "",
        "DATASET SAFETY",
        "-" * 65,
        "Synthetic data only.",
        "No real customer information.",
        "No authenticity verdicts.",
        "No fraud probabilities.",
        "Actual detector performance must be measured separately.",
        "",
    ])

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# 20. MAIN DATASET GENERATION
# ============================================================

def generate_dataset():
    """Generate and validate all 300 synthetic invoice PDFs."""

    print("\n" + "=" * 65)
    print("DOXIS SYNTHETIC INVOICE DATASET GENERATOR")
    print("=" * 65)

    validate_configuration()

    prepare_output_directories()

    ground_truth = []
    mock_records = []

    sequence = 1

    for category, category_count in CATEGORY_COUNTS.items():

        print(
            f"\nGenerating category: {category} "
            f"({category_count} documents)"
        )

        for index in range(category_count):

            document_id = f"INV-{sequence:04d}"

            canonical = create_invoice_fields(
                sequence
            )

            scenario = create_scenario(
                category,
                index,
            )

            printed = create_printed_fields(
                canonical,
                scenario,
            )

            qr_fields = create_qr_fields(
                canonical,
                scenario,
            )

            output_path = (
                SAMPLES_DIR
                / category
                / f"{document_id}.pdf"
            )

            draw_pdf(
                document_id=document_id,

                canonical=canonical,

                printed=printed,

                qr_fields=qr_fields,

                scenario=scenario,

                output_path=output_path,
            )

            ground_truth.append(
                create_ground_truth_record(
                    document_id=document_id,

                    category=category,

                    output_path=output_path,

                    canonical=canonical,

                    printed=printed,

                    qr_fields=qr_fields,

                    scenario=scenario,
                )
            )

            mock_records.append(
                create_mock_extraction_record(
                    document_id=document_id,

                    output_path=output_path,

                    printed=printed,
                )
            )

            sequence += 1

    # --------------------------------------------------------
    # VALIDATE ALL GENERATED DOCUMENTS
    # --------------------------------------------------------

    print("\nValidating generated dataset...")

    validate_dataset(
        ground_truth,
        mock_records,
    )

    # --------------------------------------------------------
    # CALCULATE SHA256 HASHES
    # --------------------------------------------------------

    print("\nCalculating SHA256 checksums...")

    for record in ground_truth:

        file_path = PROJECT_ROOT / record["file"]

        record["sha256"] = calculate_sha256(
            file_path
        )

    # --------------------------------------------------------
    # SAVE DATASET OUTPUTS
    # --------------------------------------------------------

    print("\nSaving dataset metadata...")

    save_json(
        GROUND_TRUTH_PATH,
        ground_truth,
    )

    save_json(
        MOCK_PATH,
        mock_records,
    )

    save_manifest()

    save_report(ground_truth)

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("DATASET GENERATION COMPLETED")
    print("=" * 65)

    for category, count in CATEGORY_COUNTS.items():

        print(
            f"{category:32} {count:5}"
        )

    print("-" * 65)

    print(
        f"{'TOTAL DOCUMENTS':32} {len(ground_truth):5}"
    )

    print("\nGenerated files:")

    print("1. data/test_samples/")

    print("2. data/ground_truth.json")

    print("3. data/mock_extraction/mock_extraction.json")

    print("4. data/dataset_manifest.json")

    print("5. data/generation_report.txt")

    print("\nNext: Test actual visual detection against ground truth.")


# ============================================================
# 21. EXECUTION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        generate_dataset()

    except Exception as error:

        print("\nDATASET GENERATION FAILED")

        print(f"Reason: {error}")

        raise
