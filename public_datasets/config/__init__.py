"""Dataset configuration loader.

Reads datasets.yaml and returns typed DatasetConfig objects.
Falls back gracefully when PyYAML is not installed (returns empty list
with a warning, so the rest of the pipeline still works).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_YAML_PATH = Path(__file__).with_name("datasets.yaml")


@dataclass
class DatasetConfig:
    name: str
    enabled: bool
    description: str
    source_url: str
    licence: str
    licence_url: str
    access: str                            # free | credentials_required | manual_download
    download_method: str                   # hf | manual | url
    local_dir: str
    document_types: list[str] = field(default_factory=list)
    metrics_supported: list[str] = field(default_factory=list)
    hf_repo: str | None = None
    download_url: str | None = None
    manual_instructions: str | None = None
    default_max_samples: int | None = None
    notes: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetConfig":
        return cls(
            name=data["name"],
            enabled=bool(data.get("enabled", False)),
            description=str(data.get("description", "")).strip(),
            source_url=str(data.get("source_url", "")),
            licence=str(data.get("licence", "")),
            licence_url=str(data.get("licence_url", "")),
            access=str(data.get("access", "unknown")),
            download_method=str(data.get("download_method", "manual")),
            local_dir=str(data.get("local_dir", f"datasets/{data['name']}")),
            document_types=list(data.get("document_types", [])),
            metrics_supported=list(data.get("metrics_supported", [])),
            hf_repo=data.get("hf_repo"),
            download_url=data.get("download_url"),
            manual_instructions=data.get("manual_instructions"),
            default_max_samples=data.get("default_max_samples"),
            notes=data.get("notes"),
        )


def load_dataset_configs(yaml_path: Path | None = None) -> list[DatasetConfig]:
    """Load and return all dataset configs from datasets.yaml."""
    path = yaml_path or _YAML_PATH
    if not path.exists():
        logger.warning("datasets.yaml not found at %s", path)
        return []
    try:
        import yaml  # type: ignore[import]
    except ImportError:
        logger.warning(
            "PyYAML is not installed; dataset config cannot be loaded. "
            "Install it with: pip install pyyaml"
        )
        return []
    try:
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return [DatasetConfig.from_dict(d) for d in (data.get("datasets") or [])]
    except Exception as exc:
        logger.error("Failed to load %s: %s", path, exc)
        return []
