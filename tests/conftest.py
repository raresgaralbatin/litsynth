"""Shared pytest fixtures for all test modules.

Provides:
  - minimal_paper / full_paper: individual Paper instances
  - sample_papers: list of 5 Paper objects (mix of complete and minimal)
  - sample_wos_df: 3-row DataFrame mimicking WoS XLS structure
  - wos_source_config: parsed config/sources/wos.yaml content
  - test_settings: Settings pointed at tmp_path directories
  - wos_loader: WoSLoader instance using test_settings and wos_source_config
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from litsynth.config import Settings, get_settings
from litsynth.ingestion.base import Paper
from litsynth.ingestion.wos import WoSLoader
from litsynth.paths import CONFIG_DIR

# ---------------------------------------------------------------------------
# Tests that need a real Hugging Face model
# ---------------------------------------------------------------------------


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip ``@pytest.mark.requires_model(name)`` tests whose model is not cached.

    Tests never download models: whether a download works would depend on
    the network and on HF_HUB_OFFLINE, which ``litsynth.rag`` sets on import,
    so the outcome would change with test order. Fetch models once with
    ``litsynth models download``.
    """
    for marker in item.iter_markers(name="requires_model"):
        from litsynth.hf_models import is_cached

        name = marker.args[0]
        if not is_cached(name):
            pytest.skip(f"model {name!r} not cached; run `litsynth models download`")


# ---------------------------------------------------------------------------
# Paper fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def minimal_paper() -> Paper:
    """A Paper with only the two required fields set."""
    return Paper(uid="wos:WOS000001", source_db="wos")


@pytest.fixture
def full_paper() -> Paper:
    """A Paper with all fields populated, mirroring a real WoS record."""
    return Paper(
        uid="doi:10.1234/flow.2022.001",
        title="Flow in Educational Contexts: A Systematic Review",
        abstract="This study examines the application of flow theory to educational settings.",
        year=2022,
        authors=["Smith, John A.", "Jones, Mary B.", "Brown, Kevin C."],
        keywords_author=["flow", "motivation", "learning", "education"],
        keywords_index=["educational psychology", "intrinsic motivation", "self-determination"],
        doi="10.1234/flow.2022.001",
        references=[
            "Csikszentmihalyi, M, 1975, PLAY INTRINSIC REWARDS",
            "Csikszentmihalyi, M, 1990, FLOW PSYCHOLOGY OPTIMAL",
        ],
        citation_count=42,
        research_areas=["Education & Educational Research", "Psychology"],
        source_db="wos",
        raw={"Article Title": "Flow in Educational Contexts: A Systematic Review"},
    )


@pytest.fixture
def sample_papers(minimal_paper: Paper, full_paper: Paper) -> list[Paper]:
    """List of 5 Paper objects for pipeline testing."""
    extras = [
        Paper(
            uid="doi:10.5678/motivation.2019",
            title="Intrinsic Motivation and Flow",
            abstract="Flow theory predicts optimal experience under challenge-skill balance.",
            year=2019,
            authors=["Garcia, Luis"],
            keywords_author=["intrinsic motivation", "optimal experience"],
            source_db="wos",
        ),
        Paper(
            uid="wos:WOS000099",
            title="Peak Experience in Sports",
            abstract="Athletes report flow states during high-performance competition.",
            year=2015,
            authors=["Taylor, Sam"],
            source_db="wos",
        ),
        Paper(
            uid="wos:WOS000050",
            title=None,  # no title — should still be processable if abstract exists
            abstract="A study of psychological engagement in creative tasks.",
            year=2010,
            source_db="wos",
        ),
    ]
    return [minimal_paper, full_paper] + extras


# ---------------------------------------------------------------------------
# WoS DataFrame fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_wos_df() -> pd.DataFrame:
    """Minimal 3-row DataFrame mimicking WoS XLS column structure.

    Row 0: has DOI → uid should be "doi:10.1234/a"
    Row 1: no DOI  → uid should be "wos:WOS:002"
    Row 2: no authors, no abstract — tests NaN handling
    """
    return pd.DataFrame(
        {
            "UT (Unique WOS ID)": ["WOS:001", "WOS:002", "WOS:003"],
            "Article Title": ["Title One", "Title Two", None],
            "Abstract": ["Abstract one. Flow theory.", None, "Abstract three."],
            "Publication Year": [2020.0, 2021.0, 2022.0],
            "Authors": ["Smith, J; Jones, M", "Brown, K", None],
            "Author Keywords": ["flow; motivation", None, "learning"],
            "Keywords Plus": ["educational psychology", "intrinsic motivation", None],
            "DOI": ["10.1234/a", None, "10.1234/c"],
            "Cited References": ["Ref1; Ref2", "Ref3", None],
            "Times Cited, WoS Core": [5.0, 0.0, 12.0],
            "Research Areas": ["Education", "Psychology", None],
        }
    )


# ---------------------------------------------------------------------------
# Config and loader fixtures
# ---------------------------------------------------------------------------

_WOS_SOURCE_CONFIG_PATH = CONFIG_DIR / "sources" / "wos.yaml"


@pytest.fixture
def wos_source_config() -> dict:
    """Parsed content of config/sources/wos.yaml."""
    with _WOS_SOURCE_CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture
def test_settings(tmp_path: Path, wos_source_config: dict) -> Settings:
    """Settings with all paths redirected to tmp_path."""
    stopwords_path = tmp_path / "stopwords.txt"
    stopwords_path.write_text("# empty\n", encoding="utf-8")

    config_content = {
        "paths": {
            "data_raw": str(tmp_path / "raw"),
            "data_processed": str(tmp_path / "processed"),
            "data_outputs": str(tmp_path / "outputs"),
            "stopwords": str(stopwords_path),
        },
        "preprocessing": {
            "min_token_length": 3,
            "max_vocab_size": 1000,
            "bigram_min_count": 2,
            "bigram_threshold": 5.0,
            "trigram_min_count": 2,
            "trigram_threshold": 5.0,
            "spacy_model": "en_core_sci_lg",
            "spacy_fallback_models": ["en_core_web_lg", "en_core_web_md", "en_core_web_sm"],
            "batch_size": 4,
            "allowed_pos": ["NOUN", "PROPN", "ADJ"],
        },
        "reproducibility": {"random_seed": 42},
    }
    config_path = tmp_path / "study.yaml"
    with config_path.open("w", encoding="utf-8") as f:
        yaml.dump(config_content, f)

    # Create directories
    (tmp_path / "raw").mkdir()
    (tmp_path / "processed").mkdir()
    (tmp_path / "outputs").mkdir()

    return get_settings(config_path)


@pytest.fixture
def wos_loader(wos_source_config: dict, test_settings: Settings) -> WoSLoader:
    """WoSLoader instance for unit testing."""
    return WoSLoader(wos_source_config, test_settings)
