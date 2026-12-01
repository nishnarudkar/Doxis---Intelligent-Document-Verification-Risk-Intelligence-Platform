"""Abstract base class for all public dataset adapters.

Adapter contract:
- Each adapter must implement ``load_samples()``.
- Adapters MUST NOT download data themselves; downloading is handled by scripts/.
- Adapters operate on already-downloaded data at a configurable ``dataset_root``.
- Adapters must preserve raw annotations and may add normalized fields.
- Adapters must respect ``max_samples`` to prevent accidentally loading huge datasets.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

from public_datasets.normalization.schema import NormalizedSample

logger = logging.getLogger(__name__)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the expected dataset root or index file is missing."""


class AdapterError(RuntimeError):
    """Raised when a dataset's structure is unexpected and cannot be parsed."""


class BaseAdapter(ABC):
    """Common interface for all public dataset adapters."""

    #: Override in each subclass with the canonical dataset name string.
    DATASET_NAME: str = "unknown"

    def __init__(self, dataset_root: str | Path, max_samples: int | None = None,
                 split: str | None = None):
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
        """
        self.dataset_root = Path(dataset_root)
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

    @abstractmethod
    def _iter_raw(self) -> Iterator[NormalizedSample]:
        """Yield NormalizedSample objects from raw dataset files.

        Subclasses implement this. Do not call directly — use ``load_samples()``.
        """

    def load_samples(self) -> list[NormalizedSample]:
        """Load and return normalized samples, respecting max_samples."""
        samples: list[NormalizedSample] = []
        try:
            for sample in self._iter_raw():
                samples.append(sample)
                if self.max_samples is not None and len(samples) >= self.max_samples:
                    logger.info("[%s] max_samples=%d reached; stopping early.",
                                self.DATASET_NAME, self.max_samples)
                    break
        except DatasetNotFoundError:
            raise
        except Exception as exc:
            raise AdapterError(
                f"[{self.DATASET_NAME}] Failed to load samples from {self.dataset_root}: {exc}"
            ) from exc
        logger.info("[%s] Loaded %d samples.", self.DATASET_NAME, len(samples))
        return samples

    def __repr__(self) -> str:
        return (f"{self.__class__.__name__}(root={self.dataset_root!r}, "
                f"max_samples={self.max_samples!r}, split={self.split!r})")
