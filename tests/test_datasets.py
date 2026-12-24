"""Tests for litsynth.datasets: the registry and the run identifiers it reproduces."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from litsynth.datasets import dataset_choices, get_dataset, load_registry
from litsynth.paths import CONFIG_DIR, PROJECT_ROOT

# The final runs reported in the project study. If one of these changes, a config
# file, stop list or corpus changed: that is a new run, not a regression to "fix"
# by editing this table.
FINAL_RUN_IDS = {"flow": "65fb1dd7b268", "wilden": "f8c3cb7fbe18"}


def _write_registry(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "datasets.yaml"
    path.write_text(body, encoding="utf-8")
    return path


_ENTRY = """
  config: config/flow.yaml
  data: data/corpora/x.csv
  source_config: config/sources/scopus.yaml
  loader: {loader}
  aliases: [{alias}]
"""


class TestRegistry:
    def test_real_registry_has_both_studies(self) -> None:
        assert {"flow", "wilden"} <= set(load_registry())

    def test_alias_resolves_to_canonical_dataset(self) -> None:
        assert get_dataset("csikszentmihalyi_v4").name == "flow"
        assert get_dataset("wilden_scopus").name == "wilden"

    def test_choices_include_aliases(self) -> None:
        assert {"flow", "csikszentmihalyi_v4"} <= set(dataset_choices())

    def test_unknown_dataset_raises_with_choices(self) -> None:
        with pytest.raises(KeyError, match="available"):
            get_dataset("no_such_corpus")

    def test_paths_anchored_to_project_root(self) -> None:
        ds = get_dataset("flow")
        assert ds.config.is_absolute() and ds.config.is_relative_to(PROJECT_ROOT)

    def test_duplicate_alias_rejected(self, tmp_path: Path) -> None:
        body = "a:" + _ENTRY.format(loader="scopus", alias="shared") + \
               "b:" + _ENTRY.format(loader="scopus", alias="shared")
        with pytest.raises(ValueError, match="shared"):
            load_registry(_write_registry(tmp_path, body))

    def test_unknown_loader_rejected(self, tmp_path: Path) -> None:
        body = "a:" + _ENTRY.format(loader="pubmed", alias="x")
        with pytest.raises(ValidationError, match="unknown loader"):
            load_registry(_write_registry(tmp_path, body))


@pytest.mark.parametrize("name", sorted(FINAL_RUN_IDS))
def test_final_run_ids_reproduce(name: str) -> None:
    """Config + corpus on disk must still hash to the reported run identifier."""
    ds = get_dataset(name)
    if not ds.data.exists():
        pytest.skip(f"corpus not on disk: {ds.data} (data/ is not versioned)")
    assert ds.run_id() == FINAL_RUN_IDS[name]


def test_inputs_hashed_as_bytes_have_unix_line_endings() -> None:
    """The run id hashes these files byte by byte, so a checkout that converts line endings
    would change every id. `.gitattributes` switches the conversion off for them."""
    files = [*(CONFIG_DIR / "sources").glob("*.yaml"), *(CONFIG_DIR / "stopwords").rglob("*.txt")]
    assert files
    assert [str(f) for f in files if b"\r" in f.read_bytes()] == []
