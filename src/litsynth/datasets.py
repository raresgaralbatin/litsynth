"""Dataset registry: the named corpora a study can be run on.

A *dataset* binds four things that together define a corpus: the study config
(preprocessing + model parameters), the curated data file, the source config that
maps its columns onto the canonical ``Paper`` schema, and the loader that reads it.
They are declared once in ``config/datasets.yaml``; every command takes a dataset
name instead of repeating the four paths.

The run identifier is derived from the contents of these files (see
``DataLoader._digest_run_inputs``), never from the dataset name, so renaming a
dataset or adding an alias leaves every existing run addressable.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from litsynth.config import Settings, get_settings, load_source_config
from litsynth.ingestion.base import DataLoader
from litsynth.paths import CONFIG_DIR, resolve

DEFAULT_REGISTRY: Path = CONFIG_DIR / "datasets.yaml"


class Dataset(BaseModel):
    """One registry entry: everything needed to load a corpus and identify its run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    label: str
    config: Path
    data: Path
    source_config: Path
    loader: str
    aliases: tuple[str, ...] = ()

    @field_validator("config", "data", "source_config", mode="after")
    @classmethod
    def _anchor_to_project_root(cls, value: Path) -> Path:
        """Resolve relative paths against the repository root."""
        return resolve(value)

    @field_validator("loader")
    @classmethod
    def _known_loader(cls, value: str) -> str:
        """Fail at registry load time, not halfway through a run."""
        if value not in _LOADERS:
            raise ValueError(f"unknown loader {value!r}; expected one of {sorted(_LOADERS)}")
        return value

    def settings(self) -> Settings:
        """Validated study settings for this dataset."""
        return get_settings(self.config)

    def make_loader(self, settings: Settings | None = None) -> DataLoader:
        """Instantiate the source adapter for this dataset."""
        settings = settings or self.settings()
        loader_cls = _loader_class(self.loader)
        return loader_cls(load_source_config(self.source_config), settings)

    def run_id(self, settings: Settings | None = None) -> str:
        """The 12-character run identifier of this dataset under its current config."""
        return self.make_loader(settings).compute_run_id(self.data, self.source_config)


# Loader names → import paths. Imported lazily so that `litsynth datasets` does not
# pay for pandas/xlrd of a loader it does not use.
_LOADERS: dict[str, str] = {
    "scopus": "litsynth.ingestion.scopus:ScopusLoader",
    "wos": "litsynth.ingestion.wos:WoSLoader",
}


def _loader_class(name: str) -> type[DataLoader]:
    """Import and return the loader class registered under ``name``."""
    import importlib

    module_name, class_name = _LOADERS[name].split(":")
    return getattr(importlib.import_module(module_name), class_name)


def load_registry(path: Path = DEFAULT_REGISTRY) -> dict[str, Dataset]:
    """Parse the registry file into ``{name: Dataset}``, validating every entry."""
    raw = yaml.safe_load(resolve(path).read_text(encoding="utf-8")) or {}
    registry = {name: Dataset(name=name, **entry) for name, entry in raw.items()}
    seen: dict[str, str] = {}
    for ds in registry.values():
        for key in (ds.name, *ds.aliases):
            if key in seen:
                raise ValueError(f"dataset name/alias {key!r} used by both {seen[key]!r} and {ds.name!r}")
            seen[key] = ds.name
    return registry


def dataset_choices(path: Path = DEFAULT_REGISTRY) -> list[str]:
    """All accepted names (canonical names and aliases), for argparse ``choices``."""
    registry = load_registry(path)
    return sorted({key for ds in registry.values() for key in (ds.name, *ds.aliases)})


def get_dataset(name: str, path: Path = DEFAULT_REGISTRY) -> Dataset:
    """Look up a dataset by canonical name or alias."""
    registry = load_registry(path)
    for ds in registry.values():
        if name == ds.name or name in ds.aliases:
            return ds
    raise KeyError(f"unknown dataset {name!r}; available: {', '.join(dataset_choices(path))}")


def resolve_run_id(name: str) -> tuple[str, Settings, DataLoader]:
    """Return ``(run_id, settings, loader)`` for a dataset name.

    Scripts use this instead of hard-coding run identifiers: a config change gives a
    new run_id, and the script follows it.
    """
    ds = get_dataset(name)
    settings = ds.settings()
    loader = ds.make_loader(settings)
    return loader.compute_run_id(ds.data, ds.source_config), settings, loader
