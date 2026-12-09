"""Tests for src/litsynth/rag/ — retriever, synthesizer, api, CLI.

Strategy: build a synthetic 5-paper corpus on disk, then exercise each layer.
SPECTER embeddings are stubbed with deterministic random vectors per paper.
The synthesizer is tested in mock mode (no API key required).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from litsynth.rag.api import RagAnswer, answer
from litsynth.rag.retriever import HybridRetriever, _tokenise_query, _uid_fingerprint
from litsynth.rag.settings import RagSettings
from litsynth.rag.synthesizer import Synthesizer

# ---------------------------------------------------------------------------
# Fixtures: tiny synthetic run + processed_dir
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_corpus(tmp_path: Path) -> tuple[Path, Path, str]:
    """5 papers with clearly-distinct topics so retrieval is testable."""
    run_id = "test_rag"
    processed_dir = tmp_path / "processed"
    run_dir = tmp_path / "outputs" / run_id
    processed_dir.mkdir()
    (run_dir / "bertopic").mkdir(parents=True)

    papers = [
        {
            "uid": "doi:test/001",
            "title": "Flow in virtual reality gaming environments",
            "abstract": "We study flow experiences in virtual reality games. "
                        "Subjects reported high engagement and flow states.",
            "year": 2022,
            "authors": ["Alice, A.", "Bob, B."],
            "doi": "10.1/001",
            "tokens": ["flow", "virtual", "reality", "gaming", "engagement"],
        },
        {
            "uid": "doi:test/002",
            "title": "Flow and creativity in jazz improvisation",
            "abstract": "Flow theory applied to jazz music improvisation. "
                        "Musicians describe creativity and intrinsic motivation.",
            "year": 1995,
            "authors": ["Carol, C."],
            "doi": "10.1/002",
            "tokens": ["flow", "creativity", "jazz", "improvisation", "intrinsic"],
        },
        {
            "uid": "doi:test/003",
            "title": "Tourism experience and destination loyalty",
            "abstract": "Tourists report destination loyalty driven by memorable "
                        "experiences. Flow was a moderator in some models.",
            "year": 2015,
            "authors": ["Dan, D."],
            "doi": "10.1/003",
            "tokens": ["tourism", "destination", "loyalty", "memorable", "flow"],
        },
        {
            "uid": "doi:test/004",
            "title": "Consumer materialism and life satisfaction",
            "abstract": "Materialism correlates negatively with life satisfaction. "
                        "Consumer behavior in modern markets.",
            "year": 2018,
            "authors": ["Eve, E."],
            "doi": "10.1/004",
            "tokens": ["materialism", "consumer", "satisfaction", "behavior"],
        },
        {
            "uid": "doi:test/005",
            "title": "Virtual reality applications in education",
            "abstract": "Virtual reality enables immersive learning. "
                        "Students show higher engagement vs traditional methods.",
            "year": 2023,
            "authors": ["Frank, F."],
            "doi": "10.1/005",
            "tokens": ["virtual", "reality", "education", "learning", "engagement"],
        },
    ]

    pd.DataFrame([
        {
            "uid": p["uid"], "title": p["title"], "abstract": p["abstract"],
            "year": p["year"], "authors": p["authors"], "keywords_author": [],
            "keywords_index": [], "doi": p["doi"], "references": [],
            "citation_count": None, "research_areas": [], "source_db": "test",
            "raw": "{}",
        }
        for p in papers
    ]).to_parquet(processed_dir / f"papers_{run_id}.parquet")

    (processed_dir / f"tokenized_{run_id}.json").write_text(
        json.dumps({p["uid"]: p["tokens"] for p in papers})
    )

    # SPECTER stub: orthogonal-ish vectors per "topic cluster".
    # Papers 1, 5 are VR-related → cluster around dim 0.
    # Paper 2 is flow/creativity → dim 1.
    # Paper 3 is tourism → dim 2.
    # Paper 4 is materialism → dim 3.
    rng = np.random.default_rng(0)
    embeddings = rng.standard_normal((len(papers), 768)).astype(np.float32) * 0.05
    embeddings[0, 0] = 1.0   # VR
    embeddings[4, 0] = 1.0   # VR
    embeddings[1, 1] = 1.0   # flow/creativity
    embeddings[2, 2] = 1.0   # tourism
    embeddings[3, 3] = 1.0   # materialism
    np.save(processed_dir / "embeddings_specter.npy", embeddings)
    (processed_dir / "embeddings_specter.meta.json").write_text(json.dumps({
        "n_docs": len(papers), "uid_hash": _uid_fingerprint([p["uid"] for p in papers]),
        "model_name": "stub", "embedding_dim": 768,
    }))

    # BERTopic stub: distinct topic per paper for topic-filter testing.
    pd.DataFrame([
        {
            "uid": p["uid"], "topic_id": i, "topic_label_auto": f"t{i}",
            "topic_label_llm": None, "topic_probability": 0.9,
            "is_outlier": False, "year": p["year"],
        }
        for i, p in enumerate(papers)
    ]).to_parquet(run_dir / "bertopic" / "doc_topics.parquet")

    return run_dir, processed_dir, run_id


@pytest.fixture
def small_settings() -> RagSettings:
    return RagSettings.model_validate({
        "retrieval": {
            "per_ranker_k": 5,
            "fused_k": 3,
            "rrf_k": 60,
            # The cross-encoder is a real Hugging Face model; keep these tests
            # hermetic. Reranking is covered by test_rerank_* with a stub.
            "rerank": {"enabled": False},
        },
        "synthesis": {"enabled": True, "mock": True, "max_tokens": 100},
        "filters": {
            "year_range": {"enabled": False, "start": 1900, "end": 2030},
            "topic_filter": {"enabled": False, "bertopic_topic_ids": []},
        },
        "output": {"log_subfolder": None, "save_per_query": False},
    })


@pytest.fixture
def stubbed_retriever(
    synthetic_corpus: tuple[Path, Path, str], small_settings: RagSettings
):
    """HybridRetriever with the SentenceTransformer query encoder replaced by a
    deterministic stub so tests don't need the model on disk."""
    run_dir, processed_dir, run_id = synthetic_corpus
    retriever = HybridRetriever(small_settings, run_dir, processed_dir, run_id)

    class _StubEncoder:
        @staticmethod
        def encode(query: str, show_progress_bar: bool = False) -> np.ndarray:
            """Map query keywords to the same 'cluster' dimensions the corpus uses."""
            v = np.zeros(768, dtype=np.float32)
            q = query.lower()
            if "virtual" in q or "reality" in q or "vr" in q:
                v[0] = 1.0
            elif "creativity" in q or "jazz" in q or "intrinsic" in q:
                v[1] = 1.0
            elif "tourism" in q or "destination" in q:
                v[2] = 1.0
            elif "materialism" in q or "consumer" in q:
                v[3] = 1.0
            else:
                v[0] = 0.1
            return v

    retriever._query_encoder = _StubEncoder()
    return retriever


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class TestRagSettings:
    def test_defaults_apply(self) -> None:
        s = RagSettings()
        assert s.retrieval.per_ranker_k == 30
        assert s.retrieval.fused_k == 10
        assert s.synthesis.enabled is True
        assert s.synthesis.mock is False

    def test_extra_field_rejected(self) -> None:
        with pytest.raises(Exception):
            RagSettings.model_validate({"unknown_param": True})


# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------


class TestQueryTokenization:
    def test_lowercase_split(self) -> None:
        assert _tokenise_query("Flow in VR") == ["flow", "in", "vr"]

    def test_drops_pure_punctuation(self) -> None:
        # "vr?" still contains letters, so kept; "—" is dropped
        assert _tokenise_query("VR? —") == ["vr?"]


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------


class TestHybridRetriever:
    def test_loads_corpus_and_indexes(
        self, stubbed_retriever: HybridRetriever
    ) -> None:
        assert len(stubbed_retriever.papers) == 5
        assert stubbed_retriever.embeddings.shape == (5, 768)

    def test_retrieves_vr_papers_for_vr_query(
        self, stubbed_retriever: HybridRetriever
    ) -> None:
        """Query 'virtual reality' → top results should include VR papers
        (uids ending 001 and 005)."""
        results = stubbed_retriever.retrieve("virtual reality")
        retrieved_uids = {r.paper.uid for r in results}
        assert "doi:test/001" in retrieved_uids
        assert "doi:test/005" in retrieved_uids

    def test_year_filter_applied(
        self, stubbed_retriever: HybridRetriever
    ) -> None:
        """Year filter prunes the candidate pool."""
        results = stubbed_retriever.retrieve("flow virtual reality", year_start=2020)
        for r in results:
            assert r.paper.year >= 2020

    def test_topic_filter_applied(
        self, stubbed_retriever: HybridRetriever
    ) -> None:
        """Topic filter restricts to specified BERTopic topic IDs."""
        results = stubbed_retriever.retrieve("flow", topic_ids=[1])  # only paper 2
        for r in results:
            assert r.paper.bertopic_topic_id == 1

    def test_rrf_scores_descending(
        self, stubbed_retriever: HybridRetriever
    ) -> None:
        results = stubbed_retriever.retrieve("flow")
        scores = [r.rrf_score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_no_results_when_filter_excludes_all(
        self, stubbed_retriever: HybridRetriever
    ) -> None:
        # No paper in 2099
        results = stubbed_retriever.retrieve("flow", year_start=2099)
        assert results == []

    def test_rerank_reorders_head_by_cross_encoder_score(
        self, stubbed_retriever: HybridRetriever
    ) -> None:
        """With reranking on, the head is re-sorted by cross-encoder score."""
        stubbed_retriever.settings.retrieval.rerank.enabled = True

        class _StubCrossEncoder:
            """Scores a (query, text) pair by how often 'tourism' appears in it."""

            @staticmethod
            def predict(pairs, show_progress_bar: bool = False) -> np.ndarray:
                return np.array([text.lower().count("tourism") for _, text in pairs], float)

        stubbed_retriever._cross_encoder = _StubCrossEncoder()
        results = stubbed_retriever.retrieve("flow")
        reranked = [r for r in results if r.rerank_score is not None]
        assert reranked, "rerank enabled but no result carries a rerank_score"
        scores = [r.rerank_score for r in reranked]
        assert scores == sorted(scores, reverse=True)


class TestEmbeddingSelection:
    """The retriever must use the run's own embeddings, never another corpus's."""

    def test_prefers_the_runs_own_embeddings(
        self, synthetic_corpus: tuple[Path, Path, str], small_settings: RagSettings
    ) -> None:
        run_dir, processed_dir, run_id = synthetic_corpus
        shared = np.load(processed_dir / "embeddings_specter.npy")
        own = np.ones_like(shared)
        np.save(run_dir / "bertopic" / "embeddings.npy", own)
        (run_dir / "bertopic" / "embeddings.meta.json").write_text(
            (processed_dir / "embeddings_specter.meta.json").read_text())
        retriever = HybridRetriever(small_settings, run_dir, processed_dir, run_id)
        np.testing.assert_array_equal(retriever.embeddings, own)

    def test_rejects_shared_cache_of_another_corpus_of_equal_size(
        self, synthetic_corpus: tuple[Path, Path, str], small_settings: RagSettings
    ) -> None:
        """Same document count, different uids: a count check alone would accept it."""
        run_dir, processed_dir, run_id = synthetic_corpus
        meta_path = processed_dir / "embeddings_specter.meta.json"
        meta = json.loads(meta_path.read_text())
        meta["uid_hash"] = _uid_fingerprint([f"other:{i}" for i in range(meta["n_docs"])])
        meta_path.write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="No embeddings for run"):
            HybridRetriever(small_settings, run_dir, processed_dir, run_id)


# ---------------------------------------------------------------------------
# Synthesizer (mock mode)
# ---------------------------------------------------------------------------


class TestSynthesizerMock:
    def test_mock_answer_with_results(
        self, stubbed_retriever: HybridRetriever, small_settings: RagSettings
    ) -> None:
        retrieved = stubbed_retriever.retrieve("virtual reality")
        synth = Synthesizer(small_settings)
        result = synth.synthesize("How is VR used?", retrieved)
        assert result.used_mock is True
        assert "MOCK" in result.answer_text
        assert result.input_tokens is None

    def test_mock_answer_empty_retrieval(self, small_settings: RagSettings) -> None:
        synth = Synthesizer(small_settings)
        result = synth.synthesize("nonsense", [])
        assert result.used_mock is True
        assert "No papers retrieved" in result.answer_text

    def test_mock_fires_when_no_api_key(self, small_settings: RagSettings) -> None:
        """Even with mock=false in settings, missing ANTHROPIC_API_KEY → mock."""
        small_settings.synthesis.mock = False
        with patch.dict(os.environ, {}, clear=True):
            synth = Synthesizer(small_settings)
            result = synth.synthesize("test", [])
            assert result.used_mock is True


# ---------------------------------------------------------------------------
# End-to-end api.answer()
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_answer_returns_rag_answer(
        self,
        synthetic_corpus: tuple[Path, Path, str],
        small_settings: RagSettings,
        tmp_path: Path,
    ) -> None:
        """answer() returns a RagAnswer with retrieved + synthesis populated."""
        run_dir, processed_dir, run_id = synthetic_corpus
        config_path = tmp_path / "rag_test.yaml"
        config_path.write_text(_settings_to_yaml(small_settings))

        # Pre-warm the retriever cache with a stubbed version so we don't load
        # a real SentenceTransformer in this test (slow + needs internet).
        retriever = HybridRetriever(small_settings, run_dir, processed_dir, run_id)
        retriever._query_encoder = _StubEncoderForApi()
        from litsynth.rag.api import _retriever_cache
        cache_key = f"{run_dir}|{processed_dir}|{run_id}"
        _retriever_cache[cache_key] = retriever

        try:
            result = answer(
                "What is flow in virtual reality?",
                config_path=config_path,
                run_dir=run_dir,
                processed_dir=processed_dir,
                run_id=run_id,
                save=False,
            )
            assert isinstance(result, RagAnswer)
            assert len(result.retrieved) > 0
            assert result.synthesis.used_mock is True
        finally:
            _retriever_cache.pop(cache_key, None)


class _StubEncoderForApi:
    @staticmethod
    def encode(query: str, show_progress_bar: bool = False) -> np.ndarray:
        v = np.zeros(768, dtype=np.float32)
        v[0] = 1.0 if ("virtual" in query.lower() or "reality" in query.lower()) else 0.1
        return v


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _settings_to_yaml(settings: RagSettings) -> str:
    """Re-emit settings as YAML for the from_yaml path in the api test."""
    import yaml
    return yaml.safe_dump(settings.model_dump())
