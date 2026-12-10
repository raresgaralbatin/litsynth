"""Text preprocessing pipeline.

Converts a list[Paper] into a ProcessedCorpus:
  1. Drop papers without abstract (logged).
  2. Concatenate title + abstract per paper.
  3. spaCy tokenization with POS filtering and lemmatization.
  4. Gensim Phrases for bigram detection.
  5. Gensim Phrases for trigram detection.
  6. Vocabulary construction (top-N by frequency).
  7. Filter tokens to vocabulary.
  8. Persist to data/processed/ with run_id-keyed filenames.

The spaCy model is loaded lazily on first use. en_core_sci_lg is preferred
(academic NLP); en_core_web_sm is the fallback. Both can be installed via:
  python -m spacy download en_core_web_sm
  pip install https://s3-us-west-2.amazonaws.com/ai2-s2-research/scispacy/releases/v0.5.4/en_core_sci_lg-0.5.4.tar.gz

Cache strategy: run_id is embedded in filenames. If all three cache files exist
for a given run_id, the stored result is loaded unchanged. force_recompute=True
bypasses the cache check.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from litsynth.config import resolve_spacy_model
from litsynth.ingestion.base import Paper, ProcessedCorpus

if TYPE_CHECKING:
    from litsynth.config import Settings

logger = logging.getLogger(__name__)


# Strings that a database writes INTO the abstract field to signal that no
# abstract exists. Scopus uses the first one; Python's truthiness test does
# not see it as "missing", so 26 such records reached the topic models in
# run fed396d79c96 (5 of BERTopic's 10 outliers were these). Extend this set
# when adding a source that spells its sentinel differently.
MISSING_ABSTRACT_SENTINELS: frozenset[str] = frozenset({
    "[No abstract available]",
    "No abstract available",
    "Abstract not available",
})


# Publisher copyright trailer appended to the abstract text by Scopus, e.g.
# "© 2019 Elsevier Ltd", "© The Author(s) 2024. This article is distributed
# under the terms of the Creative Commons …", "© 2020, Emerald Publishing
# Limited". Measured on the v2 corpus (2026-09-07): 1,727 of 1,825 abstracts
# (94.6 %) carry one; the text after the FIRST marker is licence boilerplate
# only (median 29 chars, max 424), never content. Stop-listing publisher
# names was tried first and rejected — it removed "elsevier" but exposed the
# trailer's other words ("limited" 11 %, "nature" 8 %, "right" 7 %) as bare
# tokens, one of which surfaced in an NMF topic. Cutting the trailer at its
# source fixes every method at once without banning any content word.
_COPYRIGHT_MARKER = re.compile(
    r"(©"                                          # the symbol itself
    r"|\(c\)\s*(?:19|20)\d{2}"                    # "(c) 2019"
    r"|\bcopyright\s*(?:©|\(c\))?\s*(?:19|20)\d{2}"   # "Copyright © 2019", "Copyright 2019"
    r"|\bcopyright\s+(?:the\s+)?authors?\b"       # "Copyright The Author(s)"
    r"|\bcopyright\s+of\s+the\b"                  # "Copyright of the Academy of Management"
    r"|\ball\s+rights\s+reserved\b"                # bare "All rights reserved."
    r"|\bcopyright\s*:?\s*(?=©)"                   # "Copyright: © …" — cut at the word, not the symbol
    r")",
    re.IGNORECASE,
)
# A marker this early in the text is not a trailer (an abstract that mentions
# © in its body); leave such texts untouched rather than truncate content.
_COPYRIGHT_MIN_POSITION = 0.25


def strip_copyright_trailer(text: str | None) -> tuple[str | None, bool]:
    """Remove a trailing publisher copyright/licence notice from abstract text.

    Returns (cleaned_text, was_stripped). Cuts from the first copyright
    marker to the end of the string, provided the marker sits in the latter
    75 % of the text. Returns the input unchanged when no marker is found,
    when the marker is too early, or when stripping would leave nothing.
    """
    if not text:
        return text, False
    m = _COPYRIGHT_MARKER.search(text)
    if m is None:
        return text, False
    if m.start() < _COPYRIGHT_MIN_POSITION * len(text):
        return text, False
    head = text[: m.start()].rstrip()
    # A notice written "Copyright © 2019 …" without a year after the word can
    # leave the bare word behind; drop a dangling "Copyright"/"Copyright:".
    head = re.sub(r"\s*\bcopyright\s*:?\s*$", "", head, flags=re.IGNORECASE).rstrip()
    if not head:
        return text, False
    return head, True


# Section labels of structured abstracts (Emerald house style, also used by a
# few other journals): "Purpose: … Design/methodology/approach: … Findings: …
# Research limitations/implications: … Practical implications: … Social
# implications: … Originality/value: …". The labels are typography, not
# content. Left in, they become tokens: on corpus v4 "originality" reached
# 8.7% of documents and "design" was inflated to 11.1%. Only the label and
# its following colon/dash are removed; the prose under it stays. A label is
# recognised only when followed by ":" or a dash, so ordinary sentences that
# begin with "Findings suggest …" are untouched.
_STRUCTURED_HEADING = re.compile(
    # A label ends with a separator: a colon (any spacing), or a dash that is
    # followed by whitespace or by a CAPITAL letter ("Purpose-Limited …").
    # A dash followed by a lower-case letter is a hyphenated word, not a
    # label ("value-in-use", "results-oriented"), and is left alone. The
    # (?-i:…) groups keep that test case-sensitive under IGNORECASE.
    r"(?:"
    # Compound labels are unambiguous: they may also be followed by whitespace
    # and a capital, or glued to a capitalised word
    # ("Design/methodology/approachUsing survey data …" occurs in Scopus).
    r"(?<![A-Za-z])"
    r"(?:Design\s*/\s*methodology\s*/\s*approach|Originality\s*/\s*value|"
    r"Research\s+limitations\s*/\s*implications|Practical\s+implications|"
    r"Social\s+implications|Theoretical\s+implications|Managerial\s+implications)"
    r"(?:\s*:\s*|\s*[–—-]\s+|\s*[–—-](?=(?-i:[A-Z]))|\s+(?=(?-i:[A-Z]))|(?=(?-i:[A-Z])))"
    r"|"
    # Single-word labels only at the start of the text or of a sentence, and
    # only with a separator, so that running text keeps its colons
    # ("in line with previous findings: the positive link …") and ordinary
    # sentences ("Findings suggest …", "the purpose of play") stay.
    r"(?:^|(?<=[.!?]\s)|(?<=[.!?]))"
    r"(?:Purpose|Findings|Design|Methodology|Approach|Implications|Originality|Value|"
    r"Methods?|Results?|Conclusions?|Background|Objectives?|Aims?)"
    r"(?:\s*:\s*|\s*[–—-]\s+|\s*[–—-](?=(?-i:[A-Z])))"
    r")",
    re.IGNORECASE | re.MULTILINE,
)


def strip_structured_headings(text: str | None) -> tuple[str | None, int]:
    """Remove structured-abstract section labels from abstract text.

    Returns (cleaned_text, n_labels_removed). A label counts only when it is
    followed by a colon or a dash and then whitespace ("Findings: …",
    "Originality/value – …"); the text after the label is kept. Returns the
    input unchanged when no label is found.
    """
    if not text:
        return text, 0
    cleaned, n = _STRUCTURED_HEADING.subn("", text)
    if n == 0:
        return text, 0
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return (cleaned if cleaned else text), (n if cleaned else 0)


def has_abstract(paper: Paper) -> bool:
    """True only if the paper carries real abstract text.

    Rejects None/empty AND the database placeholder strings above. Used by
    the Preprocessor's document filter and by BERTopic's own text filter so
    every track applies one definition of "has an abstract".
    """
    text = (paper.abstract or "").strip()
    return bool(text) and text not in MISSING_ABSTRACT_SENTINELS


class Preprocessor:
    """Converts a list of Paper objects into a tokenized, cached ProcessedCorpus.

    Config injected via constructor. No global state.
    """

    def __init__(self, settings: Settings) -> None:
        """Initialise with global settings.

        Args:
            settings: Validated Settings from config/flow.yaml.
        """
        self.settings = settings
        self._nlp: Any | None = None  # lazy-loaded spaCy model
        self._stopwords: set[str] = self._load_stopwords()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self,
        papers: list[Paper],
        run_id: str,
        input_path: Path | None = None,
        config_path: Path | None = None,
        force_recompute: bool = False,
    ) -> ProcessedCorpus:
        """Return ProcessedCorpus for the given papers and run_id.

        Loads from disk cache if all three artefact files exist for run_id.
        Recomputes and saves otherwise.

        Args:
            papers: List of Paper objects to process.
            run_id: Stable identifier (sha256[:12] of config + input bytes).
            input_path: Original source file path (stored in metadata).
            config_path: Config file path (stored in metadata).
            force_recompute: If True, ignore existing cache and recompute.

        Returns:
            ProcessedCorpus with tokenized docs, vocab, and metadata.
        """
        processed_dir = self.settings.paths.data_processed

        if not force_recompute and ProcessedCorpus.cache_exists(run_id, processed_dir):
            logger.info("Cache hit for run_id=%s — loading from disk.", run_id)
            return ProcessedCorpus.load(run_id, processed_dir)

        logger.info("Cache miss for run_id=%s — recomputing.", run_id)
        corpus = self._compute(
            papers,
            run_id,
            input_path=input_path or Path("unknown"),
            config_path=config_path or Path("unknown"),
        )
        corpus.save(processed_dir)
        logger.info(
            "ProcessedCorpus saved. run_id=%s  vocab=%d  papers=%d",
            run_id,
            len(corpus.vocab),
            len(corpus.papers),
        )
        return corpus

    # ------------------------------------------------------------------
    # Processing steps
    # ------------------------------------------------------------------

    def _compute(
        self,
        papers: list[Paper],
        run_id: str,
        input_path: Path,
        config_path: Path,
    ) -> ProcessedCorpus:
        """Full preprocessing pipeline."""
        cfg = self.settings.preprocessing

        # 1. Drop papers without an abstract. Topic modelling on title alone
        #    produces unreliable assignments (titles are too short to give a
        #    stable lexical signal), so we restrict the corpus to papers that
        #    actually carry an abstract — same filter for every track so the
        #    methods are directly comparable.
        #    has_abstract() also rejects the database sentinel
        #    "[No abstract available]" (see MISSING_ABSTRACT_SENTINELS).
        valid_papers = [p for p in papers if has_abstract(p)]
        dropped = len(papers) - len(valid_papers)
        if dropped:
            n_sentinel = sum(
                1 for p in papers
                if p.abstract and (p.abstract.strip() in MISSING_ABSTRACT_SENTINELS)
            )
            logger.info(
                "Dropped %d papers with no abstract (%d of them carried a "
                "placeholder string such as '[No abstract available]').",
                dropped, n_sentinel,
            )

        # 1b. Strip publisher copyright trailers from the abstracts. Done
        #     HERE, on the Paper objects that become ProcessedCorpus.papers,
        #     so that every consumer of raw abstract text — this tokeniser,
        #     the co-occurrence noun-chunker and BERTopic's embedder — sees
        #     the same cleaned text. Paper.raw keeps the original row.
        #     Config-driven (preprocessing.strip_copyright_trailer) and
        #     therefore part of the run_id digest.
        if cfg.strip_copyright_trailer:
            cleaned: list[Paper] = []
            n_stripped = 0
            for p in valid_papers:
                new_abs, did = strip_copyright_trailer(p.abstract)
                n_stripped += int(did)
                cleaned.append(p.model_copy(update={"abstract": new_abs}) if did else p)
            valid_papers = cleaned
            logger.info(
                "Stripped copyright trailers from %d of %d abstracts.",
                n_stripped, len(valid_papers),
            )

        # 1c. Remove structured-abstract section labels ("Purpose:",
        #     "Design/methodology/approach:", "Originality/value:" …). Same
        #     rationale and same place as 1b: every consumer of the abstract
        #     text sees the cleaned version. Config-driven
        #     (preprocessing.strip_structured_headings), part of the run_id.
        if cfg.strip_structured_headings:
            cleaned = []
            n_docs, n_labels = 0, 0
            for p in valid_papers:
                new_abs, k = strip_structured_headings(p.abstract)
                if k:
                    n_docs += 1
                    n_labels += k
                    cleaned.append(p.model_copy(update={"abstract": new_abs}))
                else:
                    cleaned.append(p)
            valid_papers = cleaned
            logger.info(
                "Removed %d structured-abstract labels from %d of %d abstracts.",
                n_labels, n_docs, len(valid_papers),
            )

        # 2. Build per-paper text (title + abstract)
        texts: list[str] = [self._get_text(p) for p in valid_papers]

        # 3. spaCy tokenization + POS filter + lemmatize
        logger.info("Running spaCy tokenization on %d documents…", len(texts))
        raw_tokens: list[list[str]] = self._tokenize_batch(texts)

        # 4 & 5. Bigram + trigram detection (extracted to _apply_phrases for testability)
        logger.info("Detecting bigrams and trigrams…")
        trigrammed: list[list[str]] = self._apply_phrases(raw_tokens)

        # 6. Build vocabulary (top-N by frequency)
        vocab = self._build_vocab(trigrammed)
        vocab_set = set(vocab)
        logger.info("Vocabulary size: %d tokens.", len(vocab))

        # 7. Filter tokens to vocabulary
        final_tokens: list[list[str]] = [
            [t for t in doc if t in vocab_set] for doc in trigrammed
        ]

        # 8. Build tokenized_docs dict and log stats
        tokenized_docs: dict[str, list[str]] = {
            paper.uid: tokens
            for paper, tokens in zip(valid_papers, final_tokens)
        }
        avg_tokens = (
            sum(len(t) for t in final_tokens) / len(final_tokens) if final_tokens else 0
        )
        freq = Counter(tok for toks in final_tokens for tok in toks)
        top20 = [w for w, _ in freq.most_common(20)]
        logger.info("Avg tokens/doc: %.1f", avg_tokens)
        logger.info("Top 20 tokens: %s", top20)

        return ProcessedCorpus(
            run_id=run_id,
            papers=valid_papers,
            tokenized_docs=tokenized_docs,
            vocab=vocab,
            config_path=config_path,
            input_path=input_path,
            created_at=datetime.now(UTC).isoformat(),
        )

    def _tokenize_batch(self, texts: list[str]) -> list[list[str]]:
        """Run spaCy pipeline and extract POS-filtered lemmas."""
        cfg = self.settings.preprocessing
        allowed_pos = set(cfg.allowed_pos)
        min_len = cfg.min_token_length

        results: list[list[str]] = []
        for doc in self.nlp.pipe(texts, batch_size=cfg.batch_size):
            tokens = [
                token.lemma_.lower()
                for token in doc
                if token.pos_ in allowed_pos
                and not token.is_stop
                and not token.is_punct
                and not token.is_space
                and len(token.lemma_) >= min_len
                and token.lemma_.lower() not in self._stopwords
                and token.lemma_.isalpha()
            ]
            results.append(tokens)
        return results

    def _apply_phrases(self, tokenized_docs: list[list[str]]) -> list[list[str]]:
        """Apply bigram and trigram detection using gensim Phrases.

        Extracted as a separate method so tests can monkeypatch it without
        requiring gensim to be installed.

        Raises:
            ModuleNotFoundError: If gensim is not installed.
                Install the locked environment: pip install -r requirements/lock.txt
        """
        cfg = self.settings.preprocessing
        try:
            from gensim.models.phrases import ENGLISH_CONNECTOR_WORDS, Phrases
            bigram_model = Phrases(
                tokenized_docs,
                min_count=cfg.bigram_min_count,
                threshold=cfg.bigram_threshold,
                connector_words=ENGLISH_CONNECTOR_WORDS,
            )
        except (ImportError, TypeError):
            # ENGLISH_CONNECTOR_WORDS not available in older gensim versions
            from gensim.models.phrases import Phrases  # type: ignore[no-redef]
            bigram_model = Phrases(
                tokenized_docs,
                min_count=cfg.bigram_min_count,
                threshold=cfg.bigram_threshold,
            )

        bigrammed = [bigram_model[doc] for doc in tokenized_docs]

        try:
            from gensim.models.phrases import ENGLISH_CONNECTOR_WORDS, Phrases  # noqa: F811
            trigram_model = Phrases(
                bigrammed,
                min_count=cfg.trigram_min_count,
                threshold=cfg.trigram_threshold,
                connector_words=ENGLISH_CONNECTOR_WORDS,
            )
        except (ImportError, TypeError):
            from gensim.models.phrases import Phrases  # type: ignore[no-redef]
            trigram_model = Phrases(
                bigrammed,
                min_count=cfg.trigram_min_count,
                threshold=cfg.trigram_threshold,
            )

        return [trigram_model[doc] for doc in bigrammed]

    def _build_vocab(self, tokenized_docs: list[list[str]]) -> list[str]:
        """Build sorted vocabulary capped at max_vocab_size by frequency."""
        freq = Counter(tok for doc in tokenized_docs for tok in doc)
        top_n = self.settings.preprocessing.max_vocab_size
        return sorted(word for word, _ in freq.most_common(top_n))

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _get_text(paper: Paper) -> str:
        """Concatenate title and abstract. Strips HTML tags, normalises unicode."""
        parts = []
        if paper.title:
            parts.append(paper.title)
        if paper.abstract:
            parts.append(paper.abstract)
        text = " ".join(parts)
        # Strip HTML tags
        text = re.sub(r"<[^>]+>", " ", text)
        # Normalise unicode (NFKC covers ligatures, superscripts, etc.)
        text = unicodedata.normalize("NFKC", text)
        return text

    @property
    def nlp(self) -> Any:
        """Lazy-load spaCy model on first access."""
        if self._nlp is None:
            self._nlp = self._load_nlp()
        return self._nlp

    def _load_nlp(self) -> Any:
        """Load the spaCy model this run is identified by.

        The model is chosen by litsynth.config.resolve_spacy_model (spacy_model
        if installed, else the first installed entry of spacy_fallback_models),
        the same function the run_id digest uses, so a fallback run gets its own
        run_id. A model that is installed but fails to load raises: it does not
        fall through to the next candidate, which would break that link.
        Parser and NER are disabled — only the tagger and lemmatizer are needed here.
        """
        import spacy

        prep = self.settings.preprocessing
        name = resolve_spacy_model(prep)
        if name is None:
            candidates = [prep.spacy_model, *prep.spacy_fallback_models]
            raise RuntimeError(
                f"No spaCy model available. Tried: {candidates}\n"
                f"Install one with: python -m spacy download {prep.spacy_model}"
            )
        if name != prep.spacy_model:
            logger.warning("spaCy model %r not installed, using fallback: %s",
                           prep.spacy_model, name)
        model = spacy.load(name, disable=["parser", "ner"])
        logger.info("Loaded spaCy model: %s", name)
        return model

    @staticmethod
    def _read_word_list(path: Path) -> set[str]:
        """Parse a one-word-per-line file. Lowercased; #-comments stripped."""
        if not path.exists():
            return set()
        return {
            line.strip().lower()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        }

    def _load_stopwords(self) -> set[str]:
        """Build the active stopword set.

        Reads the canonical union file (custom + sklearn + spaCy + gensim
        union; generated by scripts/preprocessing/build_stopwords.py) and subtracts the
        domain-signal keep-list (stopwords_keep.txt). The subtraction is a
        defence-in-depth check: the build script already subtracts the
        keep-list at generation time, but applying it again at load time
        guarantees correct behavior even if stopwords.txt is hand-edited.
        """
        stop_path = self.settings.paths.stopwords
        keep_path = self.settings.paths.stopwords_keep
        if not stop_path.exists():
            logger.warning(
                "Stopwords file not found at %s — using empty set.", stop_path
            )
            return set()
        union = self._read_word_list(stop_path)
        keep = self._read_word_list(keep_path)
        final = union - keep
        logger.info(
            "Loaded %d stopwords from %s (− %d kept from %s).",
            len(final), stop_path.name, len(keep), keep_path.name,
        )
        return final
