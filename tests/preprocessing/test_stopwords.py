"""Tests for the public-list stopword integration.

Verifies:
  - The canonical src/preprocessing/stopwords.txt contains the union of
    sklearn / spaCy / gensim public lists (minus the keep-list).
  - The original 47 academic-boilerplate entries are preserved.
  - Words in stopwords_keep.txt are NOT in the final loaded set
    (defence-in-depth subtraction in Preprocessor._load_stopwords).
  - Editing the stopword files changes the loader's run_id (so the
    ProcessedCorpus cache is correctly invalidated on next pipeline
    run).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.config import Settings, get_settings
from src.preprocessing.pipeline import Preprocessor


# ---------------------------------------------------------------------------
# Module-level facts: the canonical files + their loaded set + the keep-list
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
STOPWORDS_PATH = PROJECT_ROOT / "src" / "preprocessing" / "stopwords.txt"
KEEP_PATH = PROJECT_ROOT / "src" / "preprocessing" / "stopwords_keep.txt"


@pytest.fixture(scope="module")
def real_settings() -> Settings:
    """Real project Settings, pointing at the canonical files on disk."""
    return get_settings(PROJECT_ROOT / "config" / "base.yaml")


@pytest.fixture(scope="module")
def loaded_stopwords(real_settings: Settings) -> set[str]:
    """The set that Preprocessor._load_stopwords actually produces."""
    return Preprocessor(real_settings)._load_stopwords()


@pytest.fixture(scope="module")
def keep_list() -> set[str]:
    """Hand-curated whitelist (domain-signal words to preserve)."""
    if not KEEP_PATH.exists():
        return set()
    return {
        line.strip().lower()
        for line in KEEP_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }


# ---------------------------------------------------------------------------
# Section 1 — Union completeness across public lists
# ---------------------------------------------------------------------------


def test_stopwords_union_contains_sklearn(loaded_stopwords: set[str], keep_list: set[str]):
    """Every sklearn ENGLISH_STOP_WORDS entry must be filtered, except
    keep-list overrides."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    expected = {w.lower() for w in ENGLISH_STOP_WORDS} - keep_list
    missing = expected - loaded_stopwords
    assert not missing, (
        f"sklearn words missing from the canonical stopword set: "
        f"{sorted(missing)[:10]}{'…' if len(missing) > 10 else ''} "
        f"({len(missing)} total)"
    )


def test_stopwords_union_contains_spacy(loaded_stopwords: set[str], keep_list: set[str]):
    """Every spaCy STOP_WORDS entry must be filtered, except keep-list."""
    from spacy.lang.en.stop_words import STOP_WORDS

    expected = {w.lower() for w in STOP_WORDS} - keep_list
    missing = expected - loaded_stopwords
    assert not missing, (
        f"spaCy words missing: {sorted(missing)[:10]} ({len(missing)} total)"
    )


def test_stopwords_union_contains_gensim(loaded_stopwords: set[str], keep_list: set[str]):
    """Every gensim STOPWORDS entry must be filtered, except keep-list."""
    from gensim.parsing.preprocessing import STOPWORDS

    expected = {w.lower() for w in STOPWORDS} - keep_list
    missing = expected - loaded_stopwords
    assert not missing, (
        f"gensim words missing: {sorted(missing)[:10]} ({len(missing)} total)"
    )


# ---------------------------------------------------------------------------
# Section 2 — Original 47 custom entries still load
# ---------------------------------------------------------------------------


def test_existing_custom_words_preserved(loaded_stopwords: set[str]):
    """The original Wilden-style academic boilerplate + the focal-author
    surname must still be in the loaded set."""
    must_contain = {
        # Spot-check across the boilerplate category
        "study", "result", "finding", "literature", "respondent",
        "hypothesis", "contribution", "limitation", "research",
        # Focal author
        "csikszentmihalyi",
    }
    missing = must_contain - loaded_stopwords
    assert not missing, f"Original custom entries missing: {sorted(missing)}"


# ---------------------------------------------------------------------------
# Section 3 — Keep-list overrides the union
# ---------------------------------------------------------------------------


def test_keep_list_words_NOT_in_final_set(loaded_stopwords: set[str], keep_list: set[str]):
    """Every entry in stopwords_keep.txt must be ABSENT from the loaded
    set, even though they appear in one or more public lists."""
    if not keep_list:
        pytest.skip("Empty keep-list; nothing to assert.")
    overlap = loaded_stopwords & keep_list
    assert not overlap, (
        f"Keep-list words leaked into the stopword set: {sorted(overlap)}. "
        f"Check Preprocessor._load_stopwords and scripts/build_stopwords.py "
        f"both subtract stopwords_keep.txt."
    )


# ---------------------------------------------------------------------------
# Section 4 — Run-ID is sensitive to stopword changes
# ---------------------------------------------------------------------------


def test_run_id_changes_when_stopwords_change(test_settings, sample_wos_df, tmp_path, monkeypatch):
    """Editing the stopwords file must produce a new run_id so the
    ProcessedCorpus cache is correctly invalidated."""
    from src.ingestion.wos import WoSLoader
    import yaml

    # Write a tiny WoS XLS-like file the loader can hash deterministically
    data_path = tmp_path / "tiny.txt"
    data_path.write_text("PT J\nTI Tiny\nER\n", encoding="utf-8")

    # Write a minimal WoS source config the loader requires
    config_path = tmp_path / "wos.yaml"
    config_path.write_text(yaml.safe_dump({
        "source_db": "wos",
        "columns": {"uid": "UT (Unique WOS ID)"},
    }), encoding="utf-8")

    source_config = {"source_db": "wos", "columns": {"uid": "UT (Unique WOS ID)"}}
    loader = WoSLoader(source_config, test_settings)

    # Get the baseline run_id (stopwords.txt currently empty per fixture)
    rid_before = loader.compute_run_id(data_path, config_path)

    # Mutate the stopwords file
    test_settings.paths.stopwords.write_text("# new content\nhello\nworld\n", encoding="utf-8")

    rid_after = loader.compute_run_id(data_path, config_path)
    assert rid_before != rid_after, (
        f"run_id did not change after editing stopwords.txt: {rid_before}=={rid_after}. "
        f"compute_run_id must digest the stopword file content."
    )


# ---------------------------------------------------------------------------
# Section 5 — Sanity check on the union size
# ---------------------------------------------------------------------------


def test_loaded_set_is_substantially_larger_than_original_47(loaded_stopwords: set[str]):
    """Regression guard: ensure the public-list integration actually
    happened. The pre-integration list had 47 entries; the union should
    be at least ~300."""
    assert len(loaded_stopwords) >= 300, (
        f"Loaded only {len(loaded_stopwords)} stopwords — the public-list "
        f"integration is missing. Run scripts/build_stopwords.py."
    )
