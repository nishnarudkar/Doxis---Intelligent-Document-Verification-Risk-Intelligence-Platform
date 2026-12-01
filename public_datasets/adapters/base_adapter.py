"""Abstract base class for all public dataset adapters.

Adapter contract:
- Each adapter must implement ``load_samples()``.
- Adapters MUST NOT download data themselves; downloading is handled by scripts/.
- Adapters operate on already-downloaded data at a configurable ``dataset_root``.
- Adapters must preserve raw annotations and may add normalized fields.
- Adapters must respect ``max_samples`` to prevent accidentally loading huge datasets.
"""

from __future__ import annotations

import json
import logging
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

from pydantic import ValidationError

from public_datasets.normalization.schema import NormalizedBoundingBox, NormalizedSample

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the expected dataset root or index file is missing."""


class AdapterError(RuntimeError):
    """Raised when a dataset's structure is unexpected and cannot be parsed."""


class BaseAdapter(ABC):
    """Common interface for all public dataset adapters."""

    #: Override in each subclass with the canonical dataset name string.
    DATASET_NAME: str = "unknown"

    def __init__(self, dataset_root: str | Path, max_samples: int | None = None,
                 split: str | None = None, seed: int | None = None):
        """
        Parameters
        ----------
        dataset_root:
            Absolute or relative path to the directory where the dataset was
            downloaded and extracted.
        max_samples:
            If set, yield at most this many samples. Useful when the full
            dataset is large (e.g. RVL-CDIP).
        split:
            Dataset split to load: "train", "validation", "test", or None
            (which loads all available splits).
        seed:
            If set together with ``max_samples``, draw a reproducible random
            sample over the whole dataset. If None, take the first N.
        """
        if max_samples is not None and max_samples < 1:
            raise ValueError("max_samples must be at least 1")
        if split not in (None, "train", "validation", "test"):
            raise ValueError(f"Unknown split {split!r}; use train, validation or test")
        self.dataset_root = Path(dataset_root)
        self.seed = seed
        #: Records that could not be read: {reason: count}. Filled while iterating.
        self.load_skips: dict[str, int] = {}
        self.max_samples = max_samples
        self.split = split

    def _require_path(self, relative: str | Path) -> Path:
        """Return a path that must exist under dataset_root or raise DatasetNotFoundError."""
        p = self.dataset_root / relative
        if not p.exists():
            raise DatasetNotFoundError(
                f"[{self.DATASET_NAME}] Expected path not found: {p}\n"
                f"Run: python scripts/download_public_datasets.py --datasets {self.DATASET_NAME}"
            )
        return p

    def _skip(self, reason: str, path: Path, exc: object = "") -> None:
        self.load_skips[reason] = self.load_skips.get(reason, 0) + 1
        logger.warning("[%s] %s: %s %s", self.DATASET_NAME, reason, path, exc)

    def _read_json(self, path: Path, expect: type = dict):
        """Parse a JSON annotation; record a skip and return None if unusable."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            self._skip("unreadable_annotation", path, exc)
            return None
        if not isinstance(data, expect):
            self._skip("unexpected_annotation_structure", path)
            return None
        return data

    @staticmethod
    def _bbox(points: list) -> NormalizedBoundingBox | None:
        """Envelope of a flat [x1,y1,x2,y2,...] list or a list of (x, y) points."""
        try:
            flat = [float(v) for p in points for v in (p if isinstance(p, (list, tuple)) else [p])]
            if len(flat) < 4 or len(flat) % 2:
                return None
            xs, ys = flat[0::2], flat[1::2]
            # Annotators sometimes drag a corner slightly off the page.
            return NormalizedBoundingBox(x1=max(0, min(xs)), y1=max(0, min(ys)),
                                         x2=max(0, max(xs)), y2=max(0, max(ys)))
        except (TypeError, ValueError):
            return None

    def _find_image(self, directory: Path, stem: str) -> str | None:
        for ext in IMAGE_SUFFIXES:
            if (directory / f"{stem}{ext}").is_file():
                return (directory / f"{stem}{ext}").relative_to(self.dataset_root).as_posix()
        return None

    @abstractmethod
    def _iter_raw(self) -> Iterator[NormalizedSample]:
        """Yield NormalizedSample objects from raw dataset files.

        Subclasses implement this. Do not call directly — use ``load_samples()``.
        """

    def iter_samples(self) -> Iterator[NormalizedSample]:
        """Lazily yield samples (images are never opened here)."""
        self.load_skips.clear()
        for count, sample in enumerate(self._iter_raw(), start=1):
            yield sample
            if self.seed is None and self.max_samples is not None and count >= self.max_samples:
                return

    def load_samples(self) -> list[NormalizedSample]:
        """Load normalized samples, respecting max_samples and seed."""
        samples: list[NormalizedSample] = []
        try:
            if self.seed is None or self.max_samples is None:
                samples = list(self.iter_samples())
            else:  # reservoir sampling: bounded memory whatever the dataset size
                rng = random.Random(self.seed)
                for i, sample in enumerate(self.iter_samples()):
                    if i < self.max_samples:
                        samples.append(sample)
                    elif (slot := rng.randint(0, i)) < self.max_samples:
                        samples[slot] = sample
                samples.sort(key=lambda s: s.sample_id)
        except DatasetNotFoundError:
            raise
        except (OSError, ValidationError, AttributeError, KeyError, TypeError, ValueError) as exc:
            raise AdapterError(
                f"[{self.DATASET_NAME}] Failed to load samples from {self.dataset_root}: {exc}"
            ) from exc
        logger.info("[%s] Loaded %d samples.", self.DATASET_NAME, len(samples))
        return samples

    def __repr__(self) -> str:
        return (f"{self.__class__.__name__}(root={self.dataset_root!r}, "
                f"max_samples={self.max_samples!r}, split={self.split!r})")
