"""Single registry of dataset adapters, shared by every script."""

from __future__ import annotations

from pathlib import Path

from public_datasets.adapters.base_adapter import AdapterError, BaseAdapter
from public_datasets.adapters.cord_adapter import CORDAdapter
from public_datasets.adapters.ephoie_adapter import EPHOIEAdapter
from public_datasets.adapters.funsd_adapter import FUNSDAdapter
from public_datasets.adapters.midv500_adapter import MIDV500Adapter
from public_datasets.adapters.rvl_cdip_adapter import RVLCDIPAdapter
from public_datasets.adapters.sroie_adapter import SROIEAdapter

ADAPTERS: dict[str, type[BaseAdapter]] = {
    cls.DATASET_NAME: cls
    for cls in (FUNSDAdapter, SROIEAdapter, CORDAdapter, MIDV500Adapter, EPHOIEAdapter, RVLCDIPAdapter)
}


def create_adapter(name: str, root: str | Path, **kwargs) -> BaseAdapter:
    if name not in ADAPTERS:
        raise AdapterError(f"No adapter for {name!r}; known: {', '.join(sorted(ADAPTERS))}")
    return ADAPTERS[name](root, **kwargs)
