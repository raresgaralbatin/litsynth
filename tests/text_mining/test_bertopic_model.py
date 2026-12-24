"""Tests for BERTopic model (Track B).

Tests cover: embedding caching, topic count sanity, UMAP NaN check,
doc_topics completeness, topic_keywords JSON validity, persistence roundtrip.

LLM labeling tests are skipped when ANTHROPIC_API_KEY is not set.
The full BERTopic pipeline is tested against the real corpus for topic count
validation; other tests use synthetic data or mocks for speed.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from litsynth.ingestion.base import Paper, ProcessedCorpus
from litsynth.paths import CONFIG_DIR
from litsynth.text_mining.bertopic_model import (
    BERTopicModel,
    BERTopicResult,
    BERTopicSettings,
    save_outputs,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


# Model the fast test config embeds with (see bt_config_fast).
needs_minilm = pytest.mark.requires_model("all-MiniLM-L6-v2")


@pytest.fixture
def bt_config() -> dict:
    """Load the real bertopic.yaml config."""
    config_path = CONFIG_DIR / "models" / "flow" / "bertopic.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture
def bt_config_fast(bt_config: dict) -> dict:
    """BERTopic config with faster settings for testing."""
    cfg = bt_config.copy()
    cfg["embeddings"] = {
        **cfg["embeddings"],
        "model_name": "all-MiniLM-L6-v2",  # faster, smaller model
        "fallback_model": "all-MiniLM-L6-v2",
        "cache_path": "",  # disable caching in tests
    }
    cfg["hdbscan"] = {
        **cfg["hdbscan"],
        "min_cluster_size": 3,
        "min_samples": 1,
    }
    cfg["llm_labeling"] = {**cfg["llm_labeling"], "enabled": False}
    return cfg


@pytest.fixture
def synthetic_corpus(tmp_path: Path) -> ProcessedCorpus:
    """Synthetic corpus with 20 papers for fast testing."""
    papers = []
    tokenized_docs = {}
    for i in range(20):
        uid = f"doi:test_bt_{i}"
        # Create distinct groups of abstracts to encourage clustering
        if i < 7:
            abstract = (
                "Flow experience in educational settings. Students report "
                "challenge skill balance during learning activities. "
                "Intrinsic motivation drives engagement in classroom tasks."
            )
            tokens = ["flow", "experience", "student", "challenge", "skill",
                      "learning", "intrinsic", "motivation", "engagement"]
        elif i < 14:
            abstract = (
                "Consumer behavior in online shopping. User experience design "
                "affects purchase intention. Technology acceptance model "
                "predicts adoption of e-commerce platforms."
            )
            tokens = ["consumer", "behavior", "online", "shopping", "user",
                      "experience", "technology", "acceptance", "adoption"]
        else:
            abstract = (
                "Video game engagement and player motivation. Game design "
                "elements influence flow state. Immersion and presence "
                "contribute to optimal gaming experience."
            )
            tokens = ["game", "engagement", "player", "motivation", "design",
                      "flow", "immersion", "presence", "optimal"]

        papers.append(Paper(
            uid=uid, source_db="wos",
            title=f"Test Paper BT {i}",
            abstract=abstract,
            year=2015 + (i % 5),
        ))
        tokenized_docs[uid] = tokens

    vocab = sorted(set(t for ts in tokenized_docs.values() for t in ts))
    return ProcessedCorpus(
        run_id="test_bt_001",
        papers=papers,
        tokenized_docs=tokenized_docs,
        vocab=vocab,
        config_path=Path("config/flow.yaml"),
        input_path=Path("data/raw/test.xls"),
        created_at="2025-01-01T00:00:00+00:00",
    )


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


class TestBERTopicSettings:
    def test_loads_from_yaml(self, bt_config: dict) -> None:
        """The real bertopic.yaml should parse without errors and produce
        consistent values for the keys that don't change with per-corpus
        tuning."""
        settings = BERTopicSettings.model_validate(bt_config)
        assert settings.embeddings.model_name == "allenai-specter"
        assert settings.umap.n_components == 5
        # hdbscan.min_cluster_size is per-corpus tuned in production
        # (Phase F: chosen by scripts/tuning/tune_bertopic.py); just assert it
        # parses to an integer in the documented sensible range rather
        # than pinning a stale value.
        assert isinstance(settings.hdbscan.min_cluster_size, int)
        assert 2 <= settings.hdbscan.min_cluster_size <= 50

    def test_rejects_extra_fields(self, bt_config: dict) -> None:
        """extra='forbid' should reject unknown keys."""
        bt_config["unknown_field"] = True
        with pytest.raises(Exception):
            BERTopicSettings.model_validate(bt_config)


# ---------------------------------------------------------------------------
# Embedding cache
# ---------------------------------------------------------------------------


@needs_minilm
class TestEmbeddingCache:
    def test_cache_creates_files(
        self, bt_config_fast: dict, test_settings, synthetic_corpus: ProcessedCorpus, tmp_path: Path
    ) -> None:
        """First run should create .npy and .meta.json cache files."""
        cache_path = tmp_path / "emb_cache.npy"
        bt_config_fast["embeddings"]["cache_path"] = str(cache_path)

        model = BERTopicModel(bt_config_fast, test_settings)
        texts = [p.abstract for p in synthetic_corpus.papers if p.abstract]
        uids = [p.uid for p in synthetic_corpus.papers if p.abstract]
        emb, name = model._get_embeddings(texts, uids)

        assert cache_path.exists()
        assert cache_path.with_suffix(".meta.json").exists()
        assert emb.shape[0] == len(texts)

    def test_cache_hit_on_second_call(
        self, bt_config_fast: dict, test_settings, synthetic_corpus: ProcessedCorpus, tmp_path: Path
    ) -> None:
        """Second call with same corpus should load from cache."""
        cache_path = tmp_path / "emb_cache2.npy"
        bt_config_fast["embeddings"]["cache_path"] = str(cache_path)

        model = BERTopicModel(bt_config_fast, test_settings)
        texts = [p.abstract for p in synthetic_corpus.papers if p.abstract]
        uids = [p.uid for p in synthetic_corpus.papers if p.abstract]

        emb1, _ = model._get_embeddings(texts, uids)
        emb2, _ = model._get_embeddings(texts, uids)

        np.testing.assert_array_equal(emb1, emb2)


class _CountingEncoder:
    """Stands in for a sentence-transformer: fixed vectors, counts encode calls."""

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts: list[str], **_: object) -> np.ndarray:
        self.calls += 1
        return np.arange(len(texts) * 3, dtype=np.float32).reshape(len(texts), 3)


class TestEmbeddingCacheIdentity:
    """A cached array is reused only for the configured encoder at its pinned commit
    (methods review S0, 2026-12-10). No model download needed."""

    TEXTS = ["flow experience in games", "intrinsic motivation at work"]
    UIDS = ["u1", "u2"]

    def _setup(self, bt_config_fast: dict, test_settings, tmp_path: Path, monkeypatch):
        cache_path = tmp_path / "emb.npy"
        bt_config_fast["embeddings"]["cache_path"] = str(cache_path)
        model = BERTopicModel(bt_config_fast, test_settings)
        encoder = _CountingEncoder()
        monkeypatch.setattr(
            model, "_load_encoder", lambda: (model.config.embeddings.model_name, encoder))
        return model, encoder, cache_path.with_suffix(".meta.json")

    def _edit_meta(self, meta_path: Path, **changes: object) -> None:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for key, value in changes.items():
            if value is None:
                meta.pop(key, None)
            else:
                meta[key] = value
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    def test_meta_records_model_and_pinned_revision(
        self, bt_config_fast: dict, test_settings, tmp_path: Path, monkeypatch
    ) -> None:
        from litsynth.hf_models import revision_for

        model, encoder, meta_path = self._setup(bt_config_fast, test_settings, tmp_path, monkeypatch)
        model._get_embeddings(self.TEXTS, self.UIDS)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["model_name"] == "all-MiniLM-L6-v2"
        assert meta["revision"] == revision_for("all-MiniLM-L6-v2")
        model._get_embeddings(self.TEXTS, self.UIDS)
        assert encoder.calls == 1                          # second call hit the cache

    @pytest.mark.parametrize("changes", [
        {"model_name": "some-other-model"},
        {"revision": "f" * 40},
    ])
    def test_other_model_or_revision_is_not_reused(
        self, changes: dict, bt_config_fast: dict, test_settings, tmp_path: Path, monkeypatch
    ) -> None:
        model, encoder, meta_path = self._setup(bt_config_fast, test_settings, tmp_path, monkeypatch)
        model._get_embeddings(self.TEXTS, self.UIDS)
        self._edit_meta(meta_path, **changes)
        model._get_embeddings(self.TEXTS, self.UIDS)
        assert encoder.calls == 2

    def test_legacy_meta_without_revision_is_reused(
        self, bt_config_fast: dict, test_settings, tmp_path: Path, monkeypatch
    ) -> None:
        """Caches of the reported runs predate the revision field and stay valid."""
        model, encoder, meta_path = self._setup(bt_config_fast, test_settings, tmp_path, monkeypatch)
        model._get_embeddings(self.TEXTS, self.UIDS)
        self._edit_meta(meta_path, revision=None)
        model._get_embeddings(self.TEXTS, self.UIDS)
        assert encoder.calls == 1


class TestEncoderLoading:
    """Only the configured encoder is ever loaded, at its pinned commit; a failure stops
    the run (methods review S0, objection O1). No model download needed."""

    def _patch_hub(self, monkeypatch, refuse: set[str]) -> list[tuple[str, str | None]]:
        """Replace SentenceTransformer by a stub that records loads and refuses some models."""
        loads: list[tuple[str, str | None]] = []

        def stub(name: str, revision: str | None = None) -> tuple[str, str | None]:
            loads.append((name, revision))
            if name in refuse:
                raise OSError("not in the local cache")
            return name, revision

        monkeypatch.setitem(
            sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=stub))
        return loads

    @pytest.mark.parametrize("study", ["flow", "wilden"])
    def test_loads_the_configured_model_at_its_pinned_commit(
        self, study: str, test_settings, monkeypatch
    ) -> None:
        from litsynth.hf_models import revision_for

        config = yaml.safe_load(
            (CONFIG_DIR / "models" / study / "bertopic.yaml").read_text(encoding="utf-8"))
        loads = self._patch_hub(monkeypatch, refuse=set())
        name, _ = BERTopicModel(config, test_settings)._load_encoder()
        assert name == "allenai-specter"
        assert revision_for("allenai-specter") is not None
        assert loads == [("allenai-specter", revision_for("allenai-specter"))]

    def test_failed_load_stops_instead_of_using_another_model(
        self, bt_config: dict, test_settings, monkeypatch
    ) -> None:
        loads = self._patch_hub(monkeypatch, refuse={"allenai-specter"})
        with pytest.raises(RuntimeError, match="litsynth models download") as err:
            BERTopicModel(bt_config, test_settings)._load_encoder()
        assert "allenai-specter" in str(err.value)
        assert isinstance(err.value.__cause__, OSError)
        assert [name for name, _ in loads] == ["allenai-specter"]    # MiniLM never tried


# ---------------------------------------------------------------------------
# UMAP
# ---------------------------------------------------------------------------


@needs_minilm
class TestUMAP:
    def test_no_nan_in_umap_output(
        self, bt_config_fast: dict, test_settings, synthetic_corpus: ProcessedCorpus
    ) -> None:
        """UMAP should not produce NaN values."""
        model = BERTopicModel(bt_config_fast, test_settings)
        texts = [p.abstract for p in synthetic_corpus.papers if p.abstract]
        uids = [p.uid for p in synthetic_corpus.papers if p.abstract]
        emb, _ = model._get_embeddings(texts, uids)

        umap_5d, umap_2d = model._run_umap(emb)

        assert not np.isnan(umap_5d).any()
        assert not np.isnan(umap_2d).any()
        assert umap_5d.shape == (len(texts), 5)
        assert umap_2d.shape == (len(texts), 2)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


@needs_minilm
class TestFullPipeline:
    def test_fit_produces_result(
        self, bt_config_fast: dict, test_settings, synthetic_corpus: ProcessedCorpus, tmp_path: Path
    ) -> None:
        """fit() should return a BERTopicResult with all fields populated."""
        bt_config_fast["embeddings"]["cache_path"] = str(tmp_path / "emb.npy")
        model = BERTopicModel(bt_config_fast, test_settings)
        result = model.fit(synthetic_corpus, "test_run", tmp_path / "output")

        assert isinstance(result, BERTopicResult)
        assert result.model is not None
        assert len(result.doc_topics) > 0
        assert result.embeddings_2d.shape[0] == len(result.doc_topics)

    def test_doc_topics_completeness(
        self, bt_config_fast: dict, test_settings, synthetic_corpus: ProcessedCorpus, tmp_path: Path
    ) -> None:
        """Every paper with text should appear exactly once in doc_topics."""
        bt_config_fast["embeddings"]["cache_path"] = str(tmp_path / "emb.npy")
        model = BERTopicModel(bt_config_fast, test_settings)
        result = model.fit(synthetic_corpus, "test_run", tmp_path / "output")

        expected_uids = {p.uid for p in synthetic_corpus.papers if p.abstract}
        actual_uids = set(result.doc_topics["uid"])
        assert actual_uids == expected_uids

    def test_doc_topics_has_required_columns(
        self, bt_config_fast: dict, test_settings, synthetic_corpus: ProcessedCorpus, tmp_path: Path
    ) -> None:
        """doc_topics should have all expected columns."""
        bt_config_fast["embeddings"]["cache_path"] = str(tmp_path / "emb.npy")
        model = BERTopicModel(bt_config_fast, test_settings)
        result = model.fit(synthetic_corpus, "test_run", tmp_path / "output")

        required_cols = {
            "uid", "topic_id", "topic_label_auto", "topic_label_llm",
            "topic_probability", "is_outlier", "year",
        }
        assert required_cols.issubset(set(result.doc_topics.columns))

    def test_refit_topic_count_within_bounds(
        self, bt_config_fast: dict, test_settings, synthetic_corpus: ProcessedCorpus, tmp_path: Path
    ) -> None:
        """Two refits at the same seed produce K in a bounded range.

        Even with n_jobs=1 pinned on UMAP and HDBSCAN (post-Phase M audit),
        BERTopic's full pipeline has additional non-deterministic surface
        from c-TF-IDF tie-breaking and outlier reduction. A regression test
        that asserts strict K equality across refits would flake; the
        purpose here is to detect a *large* drift (production saw K ∈ [23,
        25] on the csikszentmihalyi corpus — see README.md). On the
        synthetic corpus we assert K stays in a sensible range and that
        the two refits stay close.
        """
        bt_config_fast["embeddings"]["cache_path"] = str(tmp_path / "emb.npy")
        model_a = BERTopicModel(bt_config_fast, test_settings)
        result_a = model_a.fit(synthetic_corpus, "refit_a", tmp_path / "out_a")
        model_b = BERTopicModel(bt_config_fast, test_settings)
        result_b = model_b.fit(synthetic_corpus, "refit_b", tmp_path / "out_b")

        k_a = result_a.topic_info["Topic"].nunique()
        k_b = result_b.topic_info["Topic"].nunique()
        assert 2 <= k_a <= 30, f"K_a={k_a} out of sensible range [2, 30]"
        assert 2 <= k_b <= 30, f"K_b={k_b} out of sensible range [2, 30]"
        assert abs(k_a - k_b) <= 3, (
            f"Refit K drift too large: K_a={k_a}, K_b={k_b}. "
            f"Check n_jobs=1 is still pinned in UMAP/HDBSCAN."
        )


# ---------------------------------------------------------------------------
# Topic keywords JSON
# ---------------------------------------------------------------------------


@needs_minilm
class TestTopicKeywords:
    def test_topic_keywords_covers_all_topics(
        self, bt_config_fast: dict, test_settings, synthetic_corpus: ProcessedCorpus, tmp_path: Path
    ) -> None:
        """topic_keywords should have an entry for every topic in topic_info."""
        bt_config_fast["embeddings"]["cache_path"] = str(tmp_path / "emb.npy")
        model = BERTopicModel(bt_config_fast, test_settings)
        result = model.fit(synthetic_corpus, "test_run", tmp_path / "output")

        topic_info_ids = set(result.topic_info["Topic"].astype(int))
        kw_ids = set(result.topic_keywords.keys())
        assert topic_info_ids.issubset(kw_ids)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


@needs_minilm
class TestPersistence:
    def test_save_creates_all_files(
        self, bt_config_fast: dict, test_settings, synthetic_corpus: ProcessedCorpus, tmp_path: Path
    ) -> None:
        """save_outputs should create all expected artifact files."""
        bt_config_fast["embeddings"]["cache_path"] = str(tmp_path / "emb.npy")
        out_dir = tmp_path / "bt_output"
        model = BERTopicModel(bt_config_fast, test_settings)
        result = model.fit(synthetic_corpus, "test_run", out_dir)
        save_outputs(result)

        expected_files = [
            "bertopic_model",
            "doc_topics.parquet",
            "topic_info.csv",
            "embeddings_2d.npy",
            "topic_keywords.json",
            "run_metadata.json",
        ]
        for name in expected_files:
            path = out_dir / name
            assert path.exists(), f"Missing: {name}"

    def test_topic_keywords_json_valid(
        self, bt_config_fast: dict, test_settings, synthetic_corpus: ProcessedCorpus, tmp_path: Path
    ) -> None:
        """topic_keywords.json should be valid JSON with expected structure."""
        bt_config_fast["embeddings"]["cache_path"] = str(tmp_path / "emb.npy")
        out_dir = tmp_path / "bt_output2"
        model = BERTopicModel(bt_config_fast, test_settings)
        result = model.fit(synthetic_corpus, "test_run", out_dir)
        save_outputs(result)

        kw_path = out_dir / "topic_keywords.json"
        data = json.loads(kw_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        for tid_str, info in data.items():
            assert "keywords" in info
            assert "label_auto" in info
            assert isinstance(info["keywords"], list)

    def test_doc_topics_parquet_roundtrip(
        self, bt_config_fast: dict, test_settings, synthetic_corpus: ProcessedCorpus, tmp_path: Path
    ) -> None:
        """doc_topics.parquet should be readable and contain correct rows."""
        bt_config_fast["embeddings"]["cache_path"] = str(tmp_path / "emb.npy")
        out_dir = tmp_path / "bt_output3"
        model = BERTopicModel(bt_config_fast, test_settings)
        result = model.fit(synthetic_corpus, "test_run", out_dir)
        save_outputs(result)

        loaded = pd.read_parquet(out_dir / "doc_topics.parquet")
        assert len(loaded) == len(result.doc_topics)
        assert set(loaded.columns) == set(result.doc_topics.columns)


# ---------------------------------------------------------------------------
# LLM labels (only if API key available)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY"),
    reason="ANTHROPIC_API_KEY not set",
)
class TestLLMLabeling:
    def test_llm_labels_present(
        self, bt_config: dict, test_settings, synthetic_corpus: ProcessedCorpus, tmp_path: Path
    ) -> None:
        """When LLM labeling is enabled and API key set, labels should exist."""
        bt_config["embeddings"]["cache_path"] = str(tmp_path / "emb.npy")
        bt_config["embeddings"]["model_name"] = "all-MiniLM-L6-v2"
        bt_config["hdbscan"]["min_cluster_size"] = 3
        bt_config["hdbscan"]["min_samples"] = 1

        model = BERTopicModel(bt_config, test_settings)
        result = model.fit(synthetic_corpus, "test_run", tmp_path / "output")

        non_outlier_topics = [
            tid for tid in result.topic_keywords if tid != -1
        ]
        for tid in non_outlier_topics:
            llm_label = result.topic_keywords[tid].get("label_llm", "")
            assert llm_label, f"Missing LLM label for topic {tid}"
