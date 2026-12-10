"""Regression tests for litsynth.pipeline.bibliometrics: the analysis results stay fixed.

The expected outputs in data/bibliometrics/ were written by the code that still read
the corpus CSV directly (commit 26a0e94); since then the bibliometric half reads Paper
records. Both tests prove that switch changed no result:

- the synthetic corpus (invented papers in the Scopus format, made by
  data/bibliometrics/make_synthetic.py) runs everywhere, CI included. Its CSVs are
  compared as tables with a relative tolerance of 1e-9 on floats, because the last
  digit of a float can differ between macOS and Linux builds of the numeric libraries;
- the flow corpus (not versioned, so the test skips without it) must reproduce every
  CSV byte for byte. It takes about a minute; ``make test-fast`` leaves it out.

Regenerate the expected files only for a deliberate change of results.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from litsynth.bibliometrics.config import load_bibliometrics_config
from litsynth.bibliometrics.data import papers_to_frame
from litsynth.config import Settings, load_source_config
from litsynth.ingestion.paper_ids import numbered_papers
from litsynth.ingestion.scopus import ScopusLoader
from litsynth.paths import CONFIG_DIR
from litsynth.pipeline.bibliometrics import run_bibliometrics, run_periods

DATA = Path(__file__).parent / "data" / "bibliometrics"
EXPECTED_SYNTHETIC = DATA / "expected_synthetic"


def _csv_names(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.glob("*.csv"))


def test_synthetic_outputs_unchanged(tmp_path: Path, test_settings: Settings) -> None:
    """Paper records → frame → every period: the CSVs of the pre-Paper code."""
    loader = ScopusLoader(load_source_config(CONFIG_DIR / "sources" / "scopus.yaml"),
                          test_settings)
    cfg = load_bibliometrics_config(DATA / "synthetic.yaml")
    papers = numbered_papers(loader, DATA / "synthetic_scopus.csv")

    run_periods(papers_to_frame(papers, cfg), cfg, tmp_path)

    assert _csv_names(tmp_path) == _csv_names(EXPECTED_SYNTHETIC)
    for name in _csv_names(tmp_path):
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / name), pd.read_csv(EXPECTED_SYNTHETIC / name),
            check_exact=False, rtol=1e-9, obj=name,
        )


def test_flow_outputs_byte_identical(tmp_path: Path) -> None:
    """`litsynth bibliometrics flow` writes the same CSV bytes as before."""
    from litsynth.datasets import get_dataset

    expected = json.loads((DATA / "flow_csv_sha256.json").read_text(encoding="utf-8"))
    corpus = get_dataset("flow").data
    if not corpus.exists():
        pytest.skip(f"corpus not on disk: {corpus} (data/ is not versioned)")
    if hashlib.sha256(corpus.read_bytes()).hexdigest() != expected["corpus_sha256"]:
        pytest.fail(f"{corpus.name} is not the corpus the expected hashes were made from")

    run_bibliometrics("flow", out_dir=tmp_path)

    produced = {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
                for name in _csv_names(tmp_path)}
    assert produced == expected["csv_sha256"]
