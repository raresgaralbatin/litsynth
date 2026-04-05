"""Tests for the Preprocessor pipeline.

spaCy is mocked to avoid requiring model downloads in CI.
Tests cover: caching, tokenization, vocabulary construction, Parquet roundtrip.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.ingestion.base import Paper, ProcessedCorpus
from src.preprocessing.pipeline import Preprocessor


# ---------------------------------------------------------------------------
# Fake spaCy components (no model download required)
# ---------------------------------------------------------------------------


class FakeToken:
    """Minimal spaCy token substitute."""

    def __init__(
        self,
        lemma: str,
        pos: str = "NOUN",
        is_stop: bool = False,
        is_punct: bool = False,
        is_space: bool = False,
    ) -> None:
        self.lemma_ = lemma
        self.pos_ = pos
        self.is_stop = is_stop
        self.is_punct = is_punct
        self.is_space = is_space


class FakeDoc:
    """Minimal spaCy Doc substitute."""

    def __init__(self, tokens: list[FakeToken]) -> None:
        self._tokens = tokens

    def __iter__(self):  # type: ignore[return]
        return iter(self._tokens)


class FakeNLP:
    """Fake spaCy NLP pipeline that tokenizes by whitespace."""

    def pipe(self, texts: list[str], batch_size: int = 16):  # type: ignore[return]
        for text in texts:
            tokens = [
                FakeToken(lemma=word.lower(), pos="NOUN")
                for word in text.split()
                if len(word) >= 3 and word.isalpha()
            ]
            yield FakeDoc(tokens)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _passthrough_phrases(self: Any, tokenized_docs: list[list[str]]) -> list[list[str]]:
    """Phrase detection no-op: returns tokens unchanged. Allows tests without gensim."""
    return tokenized_docs


@pytest.fixture
def preprocessor(test_settings) -> Preprocessor:
    """Preprocessor with FakeNLP and phrase no-op injected (no spaCy/gensim needed)."""
    p = Preprocessor(test_settings)
    p._nlp = FakeNLP()
    # Monkeypatch _apply_phrases so gensim is not required in dev/CI
    import types
    p._apply_phrases = types.MethodType(_passthrough_phrases, p)  # type: ignore[method-assign]
    return p


@pytest.fixture
def run_id() -> str:
    return "abc123def456"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPreprocessorProcess:
    def test_returns_processed_corpus(
        self, preprocessor: Preprocessor, sample_papers: list[Paper], run_id: str
    ) -> None:
        """process() should return a ProcessedCorpus."""
        corpus = preprocessor.process(sample_papers, run_id)
        assert isinstance(corpus, ProcessedCorpus)

    def test_tokenized_docs_keyed_by_uid(
        self, preprocessor: Preprocessor, sample_papers: list[Paper], run_id: str
    ) -> None:
        """tokenized_docs dict keys must match paper UIDs exactly."""
        corpus = preprocessor.process(sample_papers, run_id)
        # Papers without abstract or title are dropped; rest must be present
        valid_uids = {p.uid for p in sample_papers if p.abstract or p.title}
        assert set(corpus.tokenized_docs.keys()) == valid_uids

    def test_vocab_size_respects_max(
        self, preprocessor: Preprocessor, sample_papers: list[Paper], run_id: str
    ) -> None:
        """len(corpus.vocab) should not exceed max_vocab_size."""
        corpus = preprocessor.process(sample_papers, run_id)
        assert len(corpus.vocab) <= preprocessor.settings.preprocessing.max_vocab_size

    def test_vocab_is_sorted(
        self, preprocessor: Preprocessor, sample_papers: list[Paper], run_id: str
    ) -> None:
        """corpus.vocab should be a sorted list of strings."""
        corpus = preprocessor.process(sample_papers, run_id)
        assert corpus.vocab == sorted(corpus.vocab)

    def test_cache_hit_on_second_call(
        self, preprocessor: Preprocessor, sample_papers: list[Paper], run_id: str
    ) -> None:
        """Second call with same run_id should load from cache (not recompute)."""
        corpus1 = preprocessor.process(sample_papers, run_id)
        # Inject a broken NLP — if recomputed it would fail or return empty tokens
        preprocessor._nlp = None  # force reload attempt on next pipe() call

        corpus2 = preprocessor.process(sample_papers, run_id)
        # Cache was hit — vocab and papers must match
        assert corpus1.run_id == corpus2.run_id
        assert corpus1.vocab == corpus2.vocab
        assert len(corpus1.papers) == len(corpus2.papers)

    def test_force_recompute_ignores_cache(
        self, preprocessor: Preprocessor, sample_papers: list[Paper], run_id: str
    ) -> None:
        """force_recompute=True must always recompute."""
        corpus1 = preprocessor.process(sample_papers, run_id)
        # Verify cache exists
        assert ProcessedCorpus.cache_exists(
            run_id, preprocessor.settings.paths.data_processed
        )
        # Recompute
        corpus2 = preprocessor.process(sample_papers, run_id, force_recompute=True)
        assert corpus2.run_id == run_id

    def test_paper_without_abstract_or_title_is_dropped(
        self, preprocessor: Preprocessor, run_id: str
    ) -> None:
        """Papers with no title and no abstract should not appear in tokenized_docs."""
        bare_paper = Paper(uid="wos:BARE001", source_db="wos")
        papers = [bare_paper]
        corpus = preprocessor.process(papers, run_id + "_bare")
        assert bare_paper.uid not in corpus.tokenized_docs

    def test_stopwords_filtered_from_tokens(
        self, preprocessor: Preprocessor, tmp_path: Path, run_id: str
    ) -> None:
        """Tokens in stopwords file must not appear in tokenized output."""
        # Add 'flow' as a stopword
        preprocessor._stopwords = {"flow"}
        papers = [
            Paper(
                uid="wos:SW001",
                abstract="flow theory and optimal experience",
                source_db="wos",
            )
        ]
        corpus = preprocessor.process(papers, run_id + "_sw")
        tokens = corpus.tokenized_docs.get("wos:SW001", [])
        assert "flow" not in tokens


class TestProcessedCorpusPersistence:
    def test_parquet_roundtrip_preserves_paper_fields(
        self, preprocessor: Preprocessor, sample_papers: list[Paper], run_id: str
    ) -> None:
        """Papers saved to Parquet and reloaded must equal the originals."""
        corpus = preprocessor.process(sample_papers, run_id + "_rt")

        processed_dir = preprocessor.settings.paths.data_processed
        reloaded = ProcessedCorpus.load(run_id + "_rt", processed_dir)

        original_by_uid = {p.uid: p for p in corpus.papers}
        reloaded_by_uid = {p.uid: p for p in reloaded.papers}

        assert set(original_by_uid.keys()) == set(reloaded_by_uid.keys())
        for uid, orig in original_by_uid.items():
            reloaded_p = reloaded_by_uid[uid]
            assert orig.uid == reloaded_p.uid
            assert orig.title == reloaded_p.title
            assert orig.abstract == reloaded_p.abstract
            assert orig.year == reloaded_p.year
            assert orig.authors == reloaded_p.authors
            assert orig.source_db == reloaded_p.source_db

    def test_tokenized_docs_roundtrip(
        self, preprocessor: Preprocessor, sample_papers: list[Paper], run_id: str
    ) -> None:
        """tokenized_docs must survive save/load unchanged."""
        corpus = preprocessor.process(sample_papers, run_id + "_td")
        processed_dir = preprocessor.settings.paths.data_processed
        reloaded = ProcessedCorpus.load(run_id + "_td", processed_dir)
        assert corpus.tokenized_docs == reloaded.tokenized_docs

    def test_vocab_roundtrip(
        self, preprocessor: Preprocessor, sample_papers: list[Paper], run_id: str
    ) -> None:
        """vocab must survive save/load unchanged."""
        corpus = preprocessor.process(sample_papers, run_id + "_vt")
        processed_dir = preprocessor.settings.paths.data_processed
        reloaded = ProcessedCorpus.load(run_id + "_vt", processed_dir)
        assert corpus.vocab == reloaded.vocab

    def test_cache_exists_true_after_save(
        self, preprocessor: Preprocessor, sample_papers: list[Paper], run_id: str
    ) -> None:
        """cache_exists() should return True after process() completes."""
        preprocessor.process(sample_papers, run_id + "_ce")
        assert ProcessedCorpus.cache_exists(
            run_id + "_ce", preprocessor.settings.paths.data_processed
        )

    def test_cache_exists_false_before_run(
        self, preprocessor: Preprocessor
    ) -> None:
        """cache_exists() should return False for an unknown run_id."""
        assert not ProcessedCorpus.cache_exists(
            "000000000000", preprocessor.settings.paths.data_processed
        )

    def test_load_raises_if_files_missing(
        self, preprocessor: Preprocessor
    ) -> None:
        """ProcessedCorpus.load() should raise FileNotFoundError for unknown run_id."""
        with pytest.raises(FileNotFoundError):
            ProcessedCorpus.load(
                "nonexistent_id", preprocessor.settings.paths.data_processed
            )


class TestGetText:
    def test_combines_title_and_abstract(self) -> None:
        paper = Paper(uid="x", title="Title Here", abstract="Abstract here.", source_db="wos")
        text = Preprocessor._get_text(paper)
        assert "Title Here" in text
        assert "Abstract here." in text

    def test_handles_none_title(self) -> None:
        paper = Paper(uid="x", title=None, abstract="Only abstract.", source_db="wos")
        text = Preprocessor._get_text(paper)
        assert text == "Only abstract."

    def test_handles_none_abstract(self) -> None:
        paper = Paper(uid="x", title="Only title", abstract=None, source_db="wos")
        text = Preprocessor._get_text(paper)
        assert text == "Only title"

    def test_strips_html_tags(self) -> None:
        paper = Paper(uid="x", abstract="<p>Flow <b>theory</b>.</p>", source_db="wos")
        text = Preprocessor._get_text(paper)
        assert "<p>" not in text
        assert "<b>" not in text
        assert "Flow" in text
        assert "theory" in text
