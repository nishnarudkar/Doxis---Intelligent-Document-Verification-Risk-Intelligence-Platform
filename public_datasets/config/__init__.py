"""Dataset configuration loader.

Reads datasets.yaml and returns typed DatasetConfig objects.
Raises ConfigError with an actionable message when the file cannot be used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_YAML_PATH = Path(__file__).with_name("datasets.yaml")


class ConfigError(ValueError):
    """The dataset registry is missing or invalid."""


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
    hf_splits: list[str] = field(default_factory=list)   # Splits fetched by default
    field_aliases: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (self.source_url and self.licence):
            raise ConfigError(f"[{self.name}] source_url and licence are required")
        if self.download_method not in {"hf", "manual", "url"}:
            raise ConfigError(f"[{self.name}] invalid download_method {self.download_method!r}")
        if self.download_method == "hf" and not self.hf_repo:
            raise ConfigError(f"[{self.name}] hf_repo is required for download_method hf")
        if self.download_method == "url" and not str(self.download_url or "").startswith("https://"):
            raise ConfigError(f"[{self.name}] an https download_url is required")
        if self.default_max_samples is not None and self.default_max_samples < 1:
            raise ConfigError(f"[{self.name}] default_max_samples must be at least 1")
        parts = Path(self.local_dir).parts
        if len(parts) != 2 or parts[0] != "datasets" or ".." in parts:
            raise ConfigError(f"[{self.name}] local_dir must be datasets/<name> (git-ignored)")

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
            hf_splits=list(data.get("hf_splits") or []),
            field_aliases=dict(data.get("field_aliases") or {}),
        )


def load_dataset_configs(yaml_path: Path | None = None) -> list[DatasetConfig]:
    """Load and return all dataset configs from datasets.yaml."""
    path = yaml_path or _YAML_PATH
    try:
        import yaml
    except ImportError as exc:
        raise ConfigError("PyYAML is required. Run: pip install -r requirements.txt") from exc
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        configs = [DatasetConfig.from_dict(d) for d in (data.get("datasets") or [])]
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(f"Cannot load dataset registry {path}: {exc}") from exc
    names = [c.name for c in configs]
    if len(set(names)) != len(names):
        raise ConfigError(f"Duplicate dataset names in {path}")
    return configs
