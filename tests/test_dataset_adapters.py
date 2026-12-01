"""Unit tests for dataset adapters.

All tests use small in-memory or temporary-directory fixtures.
No real dataset download is required to run these tests.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from public_datasets.adapters.base_adapter import BaseAdapter, DatasetNotFoundError
from public_datasets.adapters.funsd_adapter import FUNSDAdapter
from public_datasets.adapters.sroie_adapter import SROIEAdapter
from public_datasets.adapters.cord_adapter import CORDAdapter
from public_datasets.adapters.midv500_adapter import MIDV500Adapter
from public_datasets.adapters.ephoie_adapter import EPHOIEAdapter
from public_datasets.adapters.rvl_cdip_adapter import RVLCDIPAdapter
from public_datasets.normalization.schema import DatasetSplit, NormalizedSample


# ---------------------------------------------------------------------------
# BaseAdapter contract
# ---------------------------------------------------------------------------

class _ConcreteAdapter(BaseAdapter):
    DATASET_NAME = "mock"

    def _iter_raw(self):
        for i in range(5):
            yield NormalizedSample(
                sample_id=f"mock_{i}",
                dataset_name=self.DATASET_NAME,
            )


def test_base_adapter_respects_max_samples():
    with tempfile.TemporaryDirectory() as tmpdir:
        adapter = _ConcreteAdapter(tmpdir, max_samples=3)
        samples = adapter.load_samples()
        assert len(samples) == 3


def test_base_adapter_loads_all_when_no_limit():
    with tempfile.TemporaryDirectory() as tmpdir:
        adapter = _ConcreteAdapter(tmpdir, max_samples=None)
        samples = adapter.load_samples()
        assert len(samples) == 5


def test_base_adapter_repr_contains_name():
    with tempfile.TemporaryDirectory() as tmpdir:
        adapter = _ConcreteAdapter(tmpdir)
        assert "_ConcreteAdapter" in repr(adapter)


# ---------------------------------------------------------------------------
# FUNSD adapter
# ---------------------------------------------------------------------------

def _make_funsd_fixture(root: Path) -> None:
    """Create minimal FUNSD-like directory structure."""
    ann_dir = root / "dataset" / "training_data" / "annotations"
    img_dir = root / "dataset" / "training_data" / "images"
    ann_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)

    sample = {
        "form": [
            {
                "id": 0, "text": "Full Name", "box": [10, 20, 100, 40],
                "linking": [[0, 1]], "label": "question",
                "words": [{"text": "Full", "box": [10, 20, 50, 40]},
                           {"text": "Name", "box": [55, 20, 100, 40]}],
            },
            {
                "id": 1, "text": "John Doe", "box": [110, 20, 200, 40],
                "linking": [], "label": "answer",
                "words": [{"text": "John", "box": [110, 20, 150, 40]},
                           {"text": "Doe", "box": [155, 20, 200, 40]}],
            },
        ]
    }
    (ann_dir / "sample001.json").write_text(json.dumps(sample), encoding="utf-8")


def test_funsd_adapter_loads_fixture():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        _make_funsd_fixture(root)
        adapter = FUNSDAdapter(root)
        samples = adapter.load_samples()
        assert len(samples) == 1
        s = samples[0]
        assert s.dataset_name == "funsd"
        assert s.document_type == "application"
        assert s.split == DatasetSplit.TRAIN
        assert len(s.text_blocks) == 2  # question + answer entities
        assert "Full Name" in s.normalized_fields


def test_funsd_adapter_raises_when_missing():
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(DatasetNotFoundError):
            FUNSDAdapter(Path(tmpdir) / "nonexistent").load_samples()


def test_funsd_adapter_skips_malformed_json():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        ann_dir = root / "dataset" / "training_data" / "annotations"
        ann_dir.mkdir(parents=True)
        (ann_dir / "bad.json").write_text("{not valid json", encoding="utf-8")
        # Should not raise; malformed file is logged and skipped
        adapter = FUNSDAdapter(root)
        samples = adapter.load_samples()
        assert samples == []


# ---------------------------------------------------------------------------
# SROIE adapter
# ---------------------------------------------------------------------------

def _make_sroie_fixture(root: Path) -> None:
    train_dir = root / "train"
    train_dir.mkdir(parents=True)
    # Create a minimal image placeholder
    (train_dir / "X00016469670.jpg").write_bytes(b"\xff\xd8\xff")  # JPEG magic
    # OCR ground truth
    (train_dir / "X00016469670.txt").write_text(
        "10,20,200,20,200,40,10,40,COMPANY NAME\n"
        "10,50,180,50,180,70,10,70,01/01/2023\n",
        encoding="utf-8",
    )
    # Key JSON
    (train_dir / "X00016469670_key.json").write_text(
        json.dumps({"company": "COMPANY NAME", "date": "01/01/2023",
                    "address": "123 Street", "total": "99.90"}),
        encoding="utf-8",
    )


def test_sroie_adapter_loads_fixture():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        _make_sroie_fixture(root)
        adapter = SROIEAdapter(root)
        samples = adapter.load_samples()
        assert len(samples) == 1
        s = samples[0]
        assert s.dataset_name == "sroie"
        assert s.document_type == "invoice"
        assert "company" in s.normalized_fields
        assert len(s.text_blocks) == 2


def test_sroie_missing_key_file_still_loads():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        train_dir = root / "train"
        train_dir.mkdir()
        (train_dir / "sample.jpg").write_bytes(b"\xff\xd8\xff")
        adapter = SROIEAdapter(root)
        samples = adapter.load_samples()
        assert len(samples) == 1
        # No fields but no crash
        assert samples[0].normalized_fields == {}


# ---------------------------------------------------------------------------
# CORD adapter
# ---------------------------------------------------------------------------

def _make_cord_fixture(root: Path) -> None:
    json_dir = root / "train" / "json"
    img_dir = root / "train" / "image"
    json_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)

    data = {
        "meta": {"image": {"width": 400, "height": 600}},
        "valid_line": [
            {
                "category": "total.total_price",
                "group_id": 1,
                "words": [
                    {
                        "quad": {"x1": 10, "y1": 100, "x2": 80, "y2": 100,
                                 "x3": 80, "y3": 120, "x4": 10, "y4": 120},
                        "is_key": 0, "row_id": 1, "text": "15.00", "confidence": 0.98,
                    }
                ],
            }
        ],
    }
    (json_dir / "receipt001.json").write_text(json.dumps(data), encoding="utf-8")
    (img_dir / "receipt001.png").write_bytes(b"\x89PNG\r\n")


def test_cord_adapter_loads_fixture():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        _make_cord_fixture(root)
        adapter = CORDAdapter(root)
        samples = adapter.load_samples()
        assert len(samples) == 1
        s = samples[0]
        assert s.dataset_name == "cord"
        assert "total_amount" in s.normalized_fields


# ---------------------------------------------------------------------------
# MIDV-500 adapter
# ---------------------------------------------------------------------------

def _make_midv500_fixture(root: Path) -> None:
    clip_dir = root / "images" / "alb_id" / "clip_01"
    clip_dir.mkdir(parents=True)
    (clip_dir / "frame001.tif").write_bytes(b"II*\x00")  # TIFF magic
    gt_dir = root / "ground_truth" / "alb_id"
    gt_dir.mkdir(parents=True)
    (gt_dir / "clip_01.json").write_text(
        json.dumps({"name": "JOHN", "surname": "DOE", "birth_date": "01-01-1990"}),
        encoding="utf-8",
    )


def test_midv500_adapter_loads_fixture():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        _make_midv500_fixture(root)
        adapter = MIDV500Adapter(root)
        samples = adapter.load_samples()
        assert len(samples) == 1
        s = samples[0]
        assert s.dataset_name == "midv500"
        assert s.document_type == "identity_document"
        assert s.normalized_fields.get("name") == "JOHN"


# ---------------------------------------------------------------------------
# EPHOIE adapter
# ---------------------------------------------------------------------------

def _make_ephoie_fixture(root: Path) -> None:
    lbl_dir = root / "labels"
    img_dir = root / "images"
    lbl_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)
    data = {
        "text_boxes": [
            {"text": "Zhang Wei", "box": [10, 10, 150, 30], "label": "name"},
            {"text": "2023-06-01", "box": [10, 40, 150, 60], "label": "date"},
        ]
    }
    (lbl_dir / "ep001.json").write_text(json.dumps(data), encoding="utf-8")
    (img_dir / "ep001.jpg").write_bytes(b"\xff\xd8\xff")


def test_ephoie_adapter_loads_fixture():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        _make_ephoie_fixture(root)
        adapter = EPHOIEAdapter(root)
        samples = adapter.load_samples()
        assert len(samples) == 1
        s = samples[0]
        assert s.dataset_name == "ephoie"
        assert s.normalized_fields.get("student_name") == "Zhang Wei"
        assert "EPHOIE" in s.metadata.get("note", "")


# ---------------------------------------------------------------------------
# RVL-CDIP adapter
# ---------------------------------------------------------------------------

def _make_rvlcdip_fixture(root: Path) -> None:
    labels_dir = root / "labels"
    img_dir = root / "images"
    labels_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)
    # label file: relative_path label_int
    lines = [
        "images/doc001.tif 1",   # form → APPLICATION
        "images/doc002.tif 11",  # invoice → INVOICE
        "images/doc003.tif 0",   # letter → OTHER
    ]
    (labels_dir / "test.txt").write_text("\n".join(lines), encoding="utf-8")
    for name in ("doc001.tif", "doc002.tif", "doc003.tif"):
        (img_dir / name).write_bytes(b"II*\x00")


def test_rvlcdip_adapter_loads_fixture():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        _make_rvlcdip_fixture(root)
        adapter = RVLCDIPAdapter(root, max_samples=10)
        samples = adapter.load_samples()
        assert len(samples) == 3
        labels = {s.classification_label for s in samples}
        assert "form" in labels
        assert "invoice" in labels


def test_rvlcdip_default_max_samples_is_applied():
    """RVL-CDIP should default to 500 max_samples, not None."""
    adapter = RVLCDIPAdapter("/nonexistent_path", max_samples=None)
    assert adapter.max_samples == 500


def test_rvlcdip_no_ocr_ground_truth():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        _make_rvlcdip_fixture(root)
        adapter = RVLCDIPAdapter(root, max_samples=10)
        samples = adapter.load_samples()
        for s in samples:
            assert s.ocr_ground_truth is None
            assert s.text_blocks == []
