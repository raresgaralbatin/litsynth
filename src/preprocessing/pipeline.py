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
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.ingestion.base import Paper, ProcessedCorpus

if TYPE_CHECKING:
    from src.config import Settings

logger = logging.getLogger(__name__)


class Preprocessor:
    """Converts a list of Paper objects into a tokenized, cached ProcessedCorpus.

    Config injected via constructor. No global state.
    """

    def __init__(self, settings: "Settings") -> None:
        """Initialise with global settings.

        Args:
            settings: Validated Settings from config/base.yaml.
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
        valid_papers = [p for p in papers if p.abstract]
        dropped = len(papers) - len(valid_papers)
        if dropped:
            logger.info("Dropped %d papers with no abstract.", dropped)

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
            created_at=datetime.now(timezone.utc).isoformat(),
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
                Install with: pip install 'research-synthesis[nlp]'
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
        """Load preferred spaCy model, falling back through the configured chain.

        Tries spacy_model first, then each entry in spacy_fallback_models in order.
        Parser and NER are disabled — only the tagger and lemmatizer are needed here.
        """
        import spacy

        primary = self.settings.preprocessing.spacy_model
        fallbacks = self.settings.preprocessing.spacy_fallback_models
        disabled = ["parser", "ner"]

        for name in [primary, *fallbacks]:
            try:
                model = spacy.load(name, disable=disabled)
                if name == primary:
                    logger.info("Loaded spaCy model: %s", name)
                else:
                    logger.warning(
                        "spaCy model %r not found, using fallback: %s", primary, name
                    )
                return model
            except OSError:
                continue

        # All candidates exhausted
        all_candidates = [primary, *fallbacks]
        raise RuntimeError(
            f"No spaCy model available. Tried: {all_candidates}\n"
            f"Install the fallback with: python -m spacy download {fallbacks[-1]}"
        )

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
        union; generated by scripts/build_stopwords.py) and subtracts the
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
