"""Tests for the run-id digest parts that exist only when a setting differs from the
reported runs (litsynth.ingestion.base, methods review S0, 2026-12-10).

The reported ids themselves are pinned in tests/test_datasets.py; these tests check
that the two parts added in S0 (methods version, embedding revision) are absent at the
reported setup and change the id when present.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import litsynth.ingestion.base as base
from litsynth.ingestion.wos import WoSLoader

_OTHER_SHA = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture
def loader_and_inputs(test_settings, tmp_path: Path) -> tuple[WoSLoader, Path, Path]:
    """A WoS loader on a tiny file; model configs are the real config/models/flow."""
    data_path = tmp_path / "tiny.txt"
    data_path.write_text("PT J\nTI Tiny\nER\n", encoding="utf-8")
    source_config = {"source_db": "wos", "columns": {"uid": "UT (Unique WOS ID)"}}
    config_path = tmp_path / "wos.yaml"
    config_path.write_text(yaml.safe_dump(source_config), encoding="utf-8")
    return WoSLoader(source_config, test_settings), data_path, config_path


def _new_parts(loader: WoSLoader) -> list[bytes]:
    """The S0 parts only (seed and spaCy-fallback parts are tested elsewhere)."""
    model_dir = loader.settings.paths.model_configs
    embedding = (yaml.safe_load((model_dir / "bertopic.yaml").read_text(encoding="utf-8"))
                 ["embeddings"]["model_name"])
    parts = loader._parts_differing_from_reported_runs(embedding, model_dir)
    return [p for p in parts if p.startswith((b"methods_version", b"embedding_revision"))]


def test_reported_setup_adds_no_new_part(loader_and_inputs) -> None:
    """Methods version 0 and the reported SPECTER commit leave the digest as before."""
    loader, _, _ = loader_and_inputs
    assert base.METHODS_VERSION == 0
    assert _new_parts(loader) == []


def test_methods_version_enters_digest(loader_and_inputs, monkeypatch) -> None:
    loader, data_path, config_path = loader_and_inputs
    rid_v0 = loader.compute_run_id(data_path, config_path)

    monkeypatch.setattr(base, "METHODS_VERSION", 1)
    assert _new_parts(loader) == [b"methods_version=1"]
    rid_v1 = loader.compute_run_id(data_path, config_path)

    monkeypatch.setattr(base, "METHODS_VERSION", 2)
    rid_v2 = loader.compute_run_id(data_path, config_path)
    assert len({rid_v0, rid_v1, rid_v2}) == 3


def test_other_embedding_revision_enters_digest(loader_and_inputs, monkeypatch) -> None:
    loader, data_path, config_path = loader_and_inputs
    rid_reported = loader.compute_run_id(data_path, config_path)

    monkeypatch.setattr(base, "revision_for", lambda name, config_dir: _OTHER_SHA)
    assert _new_parts(loader) == [f"embedding_revision={_OTHER_SHA}".encode()]
    assert loader.compute_run_id(data_path, config_path) != rid_reported


def test_unpinned_embedding_model_adds_nothing(loader_and_inputs, monkeypatch) -> None:
    """Without a pin there is no revision to record (the pins test forbids this case
    for the real configuration)."""
    loader, data_path, config_path = loader_and_inputs
    rid_reported = loader.compute_run_id(data_path, config_path)

    monkeypatch.setattr(base, "revision_for", lambda name, config_dir: None)
    assert _new_parts(loader) == []
    assert loader.compute_run_id(data_path, config_path) == rid_reported
