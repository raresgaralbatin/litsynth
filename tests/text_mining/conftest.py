"""Fixtures for text_mining tests.

Provides:
  - cooc_config: low-threshold CooccurrenceSettings dict for fast tests
  - sample_corpus: synthetic ProcessedCorpus with overlapping tokens (no spaCy needed)
  - FakeCNLP / FakeCDoc / FakeSpan / FakeCToken: spaCy noun_chunk mocks
"""

from __future__ import annotations

from pathlib import Path

import pytest

from litsynth.ingestion.base import Paper, ProcessedCorpus

# ---------------------------------------------------------------------------
# Co-occurrence config fixture (very permissive thresholds for small corpus)
# ---------------------------------------------------------------------------


@pytest.fixture
def cooc_config() -> dict:
    """Config dict with low thresholds suitable for the 10-paper test corpus."""
    return {
        "window_size": 3,
        "min_concept_freq": 1,
        "min_pmi": 0.0,
        "min_edge_weight": 1,
        "max_concepts": 50,
        "top_n_per_community": 3,
        "louvain_resolution": 1.0,
    }


# ---------------------------------------------------------------------------
# Synthetic ProcessedCorpus (no spaCy required)
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_corpus() -> ProcessedCorpus:
    """Synthetic 10-paper ProcessedCorpus with controlled token overlaps.

    Tokens are designed so that some concepts co-occur frequently enough to
    produce PMI edges. Papers span three years (2020–2022) for connectivity
    table testing.

    Abstracts contain exactly the same words as the tokenized_docs entries so
    that FakeCNLP (which splits on whitespace) extracts the same tokens and
    they match corpus.vocab.
    """
    # Token lists are the ground truth — abstracts mirror them so FakeCNLP
    # extracts exactly these tokens during _extract_noun_phrases().
    token_lists = [
        ["flow", "experience", "motivation", "challenge"],
        ["flow", "skill", "challenge", "balance"],
        ["motivation", "intrinsic", "reward", "experience"],
        ["flow", "experience", "optimal", "performance"],
        ["challenge", "skill", "learning", "motivation"],
        ["intrinsic", "reward", "flow", "engagement"],
        ["performance", "optimal", "experience", "skill"],
        ["engagement", "motivation", "challenge", "flow"],
        ["balance", "skill", "intrinsic", "learning"],
        ["reward", "performance", "engagement", "optimal"],
    ]

    papers = [
        Paper(
            uid=f"doi:test_{i}",
            source_db="wos",
            year=2020 + (i % 3),
            # Abstract exactly mirrors the token list so FakeCNLP produces
            # matching tokens that survive the vocab intersection check.
            abstract=" ".join(token_lists[i]),
        )
        for i in range(10)
    ]

    vocab = sorted({t for ts in token_lists for t in ts})
    tokenized_docs = {papers[i].uid: token_lists[i] for i in range(10)}

    return ProcessedCorpus(
        run_id="test_cooc_001",
        papers=papers,
        tokenized_docs=tokenized_docs,
        vocab=vocab,
        config_path=Path("config/flow.yaml"),
        input_path=Path("data/raw/wos.xls"),
        created_at="2025-01-01T00:00:00+00:00",
    )


# ---------------------------------------------------------------------------
# Fake spaCy components (noun_chunks mock — no model download required)
# ---------------------------------------------------------------------------


class FakeCToken:
    """Minimal spaCy Token substitute for noun chunk iteration."""

    def __init__(self, lemma: str) -> None:
        self.lemma_ = lemma

    @property
    def text(self) -> str:
        """Return lemma as text (sufficient for tests)."""
        return self.lemma_


class FakeSpan:
    """Minimal spaCy Span substitute — iterates over FakeCTokens."""

    def __init__(self, tokens: list[FakeCToken]) -> None:
        self._tokens = tokens

    def __iter__(self):  # type: ignore[return]
        return iter(self._tokens)


class FakeCDoc:
    """Minimal spaCy Doc substitute — exposes noun_chunks."""

    def __init__(self, tokens: list[str]) -> None:
        # Each word becomes its own single-token noun chunk
        self.noun_chunks = [FakeSpan([FakeCToken(t)]) for t in tokens]


class FakeCNLP:
    """Fake spaCy NLP — splits text into words and returns each as a noun chunk.

    Filters out tokens shorter than 3 characters (matches preprocessing
    min_token_length) and non-alpha tokens.
    """

    def pipe(self, texts, batch_size: int = 16):  # type: ignore[return]
        for text in texts:
            tokens = [
                w.lower()
                for w in text.split()
                if w.isalpha() and len(w) >= 3
            ]
            yield FakeCDoc(tokens)
