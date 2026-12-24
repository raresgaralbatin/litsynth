"""BERTopic topic modeling — Track B (modern topic modeling).

Methodology:
  BERTopic (Grootendorst, 2022) is a modular topic model that chains four steps:
    1. Document embeddings    (sentence-transformers → dense vectors)
    2. Dimensionality reduction (UMAP → low-dim manifold)
    3. Clustering              (HDBSCAN → density-based cluster labels)
    4. Topic representation    (c-TF-IDF → interpretable keyword lists)

  This implementation adds:
    - Embedding caching (most expensive step; never recomputed unless corpus changes)
    - Separate 2D UMAP for visualization (clustering uses 5D)
    - LLM-generated topic labels via Claude API (graceful fallback to auto labels)
    - Outlier reduction via probability distributions
    - Full persistence of all artifacts

  Design for small corpora (~500 documents):
    UMAP and HDBSCAN defaults are tuned for 10,000+ documents. On 477 abstracts:
    - n_neighbors=10 (not 15) to preserve local structure
    - min_cluster_size=8 to allow niche academic topics
    - min_samples=3 for moderate noise sensitivity
    These choices are documented in config/models/<study>/bertopic.yaml.

Reference:
  Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based
  TF-IDF procedure. arXiv:2203.05794.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from litsynth.hf_models import revision_for
from litsynth.paths import CONFIG_DIR

if TYPE_CHECKING:
    from bertopic import BERTopic

    from litsynth.config import Settings
    from litsynth.ingestion.base import ProcessedCorpus

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration schema
# ---------------------------------------------------------------------------


class EmbeddingSettings(BaseModel):
    """Sentence embedding model configuration."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = "allenai-specter"
    # Not used since 2026-12-24: a failed load stops the run (see _load_encoder). The key
    # stays because the values of bertopic.yaml are part of the reported run ids; S6 decides.
    fallback_model: str = "all-MiniLM-L6-v2"
    batch_size: int = 32
    cache_path: str = "data/processed/embeddings_specter.npy"


class UMAPSettings(BaseModel):
    """UMAP dimensionality reduction settings."""

    model_config = ConfigDict(extra="forbid")

    n_neighbors: int = 10
    n_components: int = 5
    n_components_viz: int = 2
    min_dist: float = 0.0
    metric: str = "cosine"


class HDBSCANSettings(BaseModel):
    """HDBSCAN clustering settings."""

    model_config = ConfigDict(extra="forbid")

    min_cluster_size: int = 8
    min_samples: int = 3
    cluster_selection_method: str = "eom"
    prediction_data: bool = True


class CTFIDFSettings(BaseModel):
    """c-TF-IDF representation settings."""

    model_config = ConfigDict(extra="forbid")

    reduce_frequent_words: bool = True
    bm25_weighting: bool = False


class RepresentationSettings(BaseModel):
    """Topic keyword representation settings."""

    model_config = ConfigDict(extra="forbid")

    use_mmr: bool = True
    mmr_diversity: float = 0.3
    top_n_words: int = 15
    top_n_words_display: int = 10


class LLMLabelingSettings(BaseModel):
    """LLM-based topic labeling settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 100


class TopicReductionSettings(BaseModel):
    """Topic count reduction settings."""

    model_config = ConfigDict(extra="forbid")

    auto_reduce: bool = False
    min_topics: int = 5
    max_topics: int = 20


class OutlierReductionSettings(BaseModel):
    """Outlier document reassignment settings."""

    model_config = ConfigDict(extra="forbid")

    strategy: str = "distributions"
    threshold: float = 0.1


class BERTopicSettings(BaseModel):
    """Top-level BERTopic configuration, validated from bertopic.yaml."""

    model_config = ConfigDict(extra="forbid")

    embeddings: EmbeddingSettings = EmbeddingSettings()
    umap: UMAPSettings = UMAPSettings()
    hdbscan: HDBSCANSettings = HDBSCANSettings()
    ctfidf: CTFIDFSettings = CTFIDFSettings()
    representation: RepresentationSettings = RepresentationSettings()
    llm_labeling: LLMLabelingSettings = LLMLabelingSettings()
    topic_reduction: TopicReductionSettings = TopicReductionSettings()
    outlier_reduction: OutlierReductionSettings = OutlierReductionSettings()


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class BERTopicResult:
    """Output of BERTopicModel.fit().

    Carries the fitted model, topic metadata, document assignments,
    2D embeddings for visualization, and the config used for reproducibility.
    """

    model: Any  # fitted BERTopic instance; Any because BERTopic is an optional dep
    topic_info: pd.DataFrame          # BERTopic's get_topic_info() output
    doc_topics: pd.DataFrame          # uid, topic_id, label_auto, label_llm, prob, year
    embeddings_2d: np.ndarray         # (n_docs, 2) UMAP coordinates for scatter plot
    embeddings_full: np.ndarray       # (n_docs, embedding_dim) raw sentence embeddings
    config_used: dict[str, Any]       # full config dict for reproducibility
    run_id: str = ""
    output_dir: Path = field(default_factory=lambda: Path("."))
    topic_keywords: dict[int, dict[str, Any]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# BERTopicModel
# ---------------------------------------------------------------------------


class BERTopicModel:
    """BERTopic pipeline for academic literature topic modeling.

    Usage:
        model = BERTopicModel(settings)
        result = model.fit(corpus, run_id, output_dir)
    """

    def __init__(self, bt_config: dict[str, Any], settings: Settings) -> None:
        """Initialise with parsed bertopic.yaml dict and global settings.

        Args:
            bt_config: Parsed content of config/models/<study>/bertopic.yaml.
            settings: Global Settings (paths, seeds, spacy config).
        """
        self.config = BERTopicSettings.model_validate(bt_config)
        self.settings = settings
        self.seed = settings.reproducibility.random_seed

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        corpus: ProcessedCorpus,
        run_id: str,
        output_dir: Path,
    ) -> BERTopicResult:
        """Run the full BERTopic pipeline.

        Args:
            corpus: ProcessedCorpus from preprocessing.
            run_id: Run identifier for persistence.
            output_dir: Directory for saving artifacts.

        Returns:
            BERTopicResult with fitted model and all outputs.
        """
        cfg = self.config

        # Restrict to papers with an abstract. Same filter as the
        # preprocessing pipeline so all tracks operate on the same subset.
        # BERTopic's c-TF-IDF operates on raw text with its own tokenizer,
        # not on our pre-tokenized sequences — BERTopic needs the original
        # word forms for its CountVectorizer.
        from litsynth.preprocessing.pipeline import has_abstract  # one definition, every track
        papers_with_text = [p for p in corpus.papers if has_abstract(p)]
        texts = []
        for p in papers_with_text:
            parts = []
            if p.title:
                parts.append(p.title)
            parts.append(p.abstract)
            texts.append(" ".join(parts))
        uids = [p.uid for p in papers_with_text]
        years = [p.year for p in papers_with_text]
        n_docs = len(texts)
        logger.info(
            "BERTopic: %d documents with abstract (out of %d total).",
            n_docs, len(corpus.papers),
        )

        # Step 1 — Embedding
        logger.info("Step 1: computing document embeddings…")
        embeddings, model_name = self._get_embeddings(texts, uids, output_dir)
        logger.info("  Embeddings shape: %s, model: %s", embeddings.shape, model_name)

        # Step 2 — UMAP (two reductions: 5D for clustering, 2D for visualization)
        logger.info("Step 2: UMAP dimensionality reduction…")
        umap_5d, umap_2d = self._run_umap(embeddings)

        # Step 3 — HDBSCAN clustering on 5D UMAP output
        logger.info("Step 3: HDBSCAN clustering…")
        hdbscan_model, labels = self._run_hdbscan(umap_5d)

        # Step 4 — BERTopic fit with pre-computed components
        logger.info("Step 4: fitting BERTopic (c-TF-IDF + representation)…")
        topic_model = self._fit_bertopic(texts, embeddings, umap_5d, hdbscan_model)

        # Step 5 — Outlier reduction
        logger.info("Step 5: outlier reduction (strategy=%s)…", cfg.outlier_reduction.strategy)
        topic_model = self._reduce_outliers(topic_model, texts, embeddings)

        # Step 6 — LLM labeling
        llm_labels = {}
        if cfg.llm_labeling.enabled:
            logger.info("Step 6: LLM topic labeling…")
            llm_labels = self._generate_llm_labels(topic_model)

        # Step 7 — Build result
        logger.info("Step 7: building document-topic assignments…")
        result = self._build_result(
            topic_model, texts, uids, years, umap_2d, embeddings,
            llm_labels, run_id, output_dir,
        )

        return result

    # ------------------------------------------------------------------
    # Step 1 — Embeddings
    # ------------------------------------------------------------------

    def _get_embeddings(
        self, texts: list[str], uids: list[str], run_output_dir: Path | None = None
    ) -> tuple[np.ndarray, str]:
        """Compute or load cached sentence embeddings.

        Cache validation: checks that the cached embeddings were built from the
        same corpus by comparing document count and a hash of the first 10 UIDs.
        If the cache is invalid or missing, embeddings are recomputed and saved.

        Returns:
            Tuple of (embeddings array, model name used).
        """
        cfg_emb = self.config.embeddings
        cache_enabled = bool(cfg_emb.cache_path)
        # Per-run path (2026-09-11): the configured cache is a single shared file, so a later
        # run on another corpus overwrites it and the earlier run's embeddings are gone. Since
        # the encoder does not return bit-identical vectors across processes, and BERTopic's
        # clustering is sensitive to differences at that scale, a run cannot be reproduced
        # from its own artefacts unless its embedding array is kept beside them.
        cache_path = (run_output_dir / "embeddings.npy") if cache_enabled and run_output_dir else (
            Path(cfg_emb.cache_path) if cache_enabled else None)
        meta_path = cache_path.with_suffix(".meta.json") if cache_path else None

        # Build corpus fingerprint for cache validation.
        # The text itself is hashed (2026-09-11). Identifying a corpus by its document
        # count and the first ten uids alone is not enough: preprocessing changes the text
        # the encoder sees — the copyright-trailer and structured-heading removal both do —
        # while leaving the count and the uids untouched, so a stale array was reused and
        # the topics were computed from embeddings of text the corpus no longer contained.
        corpus_hash = hashlib.sha256(
            "|".join(uids[:10]).encode()
        ).hexdigest()[:12]
        text_hash = hashlib.sha256(
            "\u241f".join(texts).encode("utf-8")
        ).hexdigest()[:16]
        expected_meta = {
            "n_docs": len(texts),
            "uid_hash": corpus_hash,
            "text_hash": text_hash,
        }

        # Try loading from cache.
        # The cache must also come from the configured encoder at its pinned commit
        # (2026-12-10). Before, any array with the right corpus fingerprint was reused,
        # so a shared cache_path silently served another model's vectors. Caches written
        # before revisions were recorded carry no "revision" key; they are accepted,
        # because they were written at the commit that is now pinned
        # (config/hf_models.yaml records the commit dates).
        pinned_revision = revision_for(cfg_emb.model_name)
        if cache_path and meta_path and cache_path.exists() and meta_path.exists():
            try:
                cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (
                    cached_meta.get("n_docs") == expected_meta["n_docs"]
                    and cached_meta.get("uid_hash") == expected_meta["uid_hash"]
                    and cached_meta.get("text_hash") == expected_meta["text_hash"]
                    and cached_meta.get("model_name", cfg_emb.model_name) == cfg_emb.model_name
                    and cached_meta.get("revision", pinned_revision) == pinned_revision
                ):
                    embeddings = np.load(cache_path)
                    model_used = cached_meta.get("model_name", cfg_emb.model_name)
                    logger.info("  Loaded cached embeddings from %s", cache_path)
                    return embeddings, model_used
                else:
                    logger.info("  Cache fingerprint mismatch — recomputing.")
            except (json.JSONDecodeError, KeyError):
                logger.warning("  Corrupt cache metadata — recomputing.")

        # Compute embeddings
        model_name, encoder = self._load_encoder()
        t0 = time.perf_counter()
        embeddings = encoder.encode(
            texts,
            batch_size=cfg_emb.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        elapsed = time.perf_counter() - t0
        logger.info("  Encoded %d documents in %.1fs.", len(texts), elapsed)

        # Save cache (skip if caching is disabled)
        if cache_path and meta_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, embeddings)
            meta = {**expected_meta, "model_name": model_name,
                    "revision": revision_for(model_name),
                    "embedding_dim": int(embeddings.shape[1])}
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            logger.info("  Cached embeddings to %s", cache_path)

        return embeddings, model_name

    def _load_encoder(self) -> tuple[str, Any]:
        """Load the configured sentence-transformer at its pinned commit, or stop.

        There is no fallback. The run id names the configured model, so topics made with
        another one would be stored under the wrong id (methods review S0, objection O1).

        Returns:
            Tuple of (model_name, SentenceTransformer instance).

        Raises:
            RuntimeError: if the configured model cannot be loaded, whatever the cause.
        """
        from sentence_transformers import SentenceTransformer

        name = self.config.embeddings.model_name
        try:
            # Pinned hub commit (config/hf_models.yaml); None loads the cached main.
            model = SentenceTransformer(name, revision=revision_for(name))
        except Exception as exc:
            raise RuntimeError(
                f"The embedding model {name!r} could not be loaded ({exc}). Fetch it with "
                f"`litsynth models download`, or set another embeddings.model_name in the "
                f"study's bertopic.yaml, which gives the run its own id."
            ) from exc
        logger.info("  Loaded sentence-transformer model: %s", name)
        return name, model

    # ------------------------------------------------------------------
    # Step 2 — UMAP
    # ------------------------------------------------------------------

    def _run_umap(
        self, embeddings: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run two UMAP reductions: 5D for clustering, 2D for visualization.

        Both UMAPs are fit on ALL embeddings (not a subset). On 477 documents
        this is fast (<5 seconds). Using the same random_state ensures
        reproducibility across runs.

        Returns:
            Tuple of (umap_5d array, umap_2d array).
        """
        from umap import UMAP

        cfg_umap = self.config.umap

        # 5D reduction for HDBSCAN clustering input.
        # Higher dimensionality preserves more distance information than 2D,
        # giving HDBSCAN a richer signal for density estimation.
        t0 = time.perf_counter()
        umap_5d_model = UMAP(
            n_neighbors=cfg_umap.n_neighbors,
            n_components=cfg_umap.n_components,
            min_dist=cfg_umap.min_dist,
            metric=cfg_umap.metric,
            random_state=self.seed,
            n_jobs=1,  # determinism: parallel UMAP at fixed seed still varies
        )
        umap_5d = umap_5d_model.fit_transform(embeddings)
        t_5d = time.perf_counter() - t0

        # 2D reduction for scatter plot visualization only.
        # This is a separate reduction because 2D distorts distances enough
        # to degrade HDBSCAN performance, but is necessary for human-readable
        # scatter plots. min_dist=0.1 gives slightly more spread for readability.
        t1 = time.perf_counter()
        umap_2d_model = UMAP(
            n_neighbors=cfg_umap.n_neighbors,
            n_components=cfg_umap.n_components_viz,
            min_dist=0.1,  # slightly higher than clustering UMAP for visual spread
            metric=cfg_umap.metric,
            random_state=self.seed,
            n_jobs=1,
        )
        umap_2d = umap_2d_model.fit_transform(embeddings)
        t_2d = time.perf_counter() - t1

        if np.isnan(umap_5d).any():
            raise ValueError("NaN in 5D UMAP output")
        if np.isnan(umap_2d).any():
            raise ValueError("NaN in 2D UMAP output")

        logger.info(
            "  UMAP 5D: %.1fs, shape=%s | UMAP 2D: %.1fs, shape=%s",
            t_5d, umap_5d.shape, t_2d, umap_2d.shape,
        )
        return umap_5d, umap_2d

    # ------------------------------------------------------------------
    # Step 3 — HDBSCAN
    # ------------------------------------------------------------------

    def _run_hdbscan(
        self, umap_5d: np.ndarray
    ) -> tuple[Any, np.ndarray]:
        """Run HDBSCAN clustering on the 5D UMAP output.

        Returns the fitted HDBSCAN model and the cluster labels.
        Logs diagnostic statistics about the clustering result.

        Returns:
            Tuple of (hdbscan model, labels array).
        """
        from hdbscan import HDBSCAN

        cfg_h = self.config.hdbscan
        hdbscan_model = HDBSCAN(
            min_cluster_size=cfg_h.min_cluster_size,
            min_samples=cfg_h.min_samples,
            cluster_selection_method=cfg_h.cluster_selection_method,
            prediction_data=cfg_h.prediction_data,
            core_dist_n_jobs=1,  # determinism: parallel core-distance compute reorders ties
        )
        labels = hdbscan_model.fit_predict(umap_5d)

        # Diagnostic logging
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_outliers = int((labels == -1).sum())
        cluster_ids = [c for c in set(labels) if c != -1]
        if cluster_ids:
            sizes = [int((labels == c).sum()) for c in cluster_ids]
            logger.info(
                "  HDBSCAN: %d clusters, %d outliers (%.1f%%).",
                n_clusters, n_outliers, 100 * n_outliers / len(labels),
            )
            logger.info(
                "  Cluster sizes: min=%d, max=%d, mean=%.1f, median=%.1f",
                min(sizes), max(sizes), np.mean(sizes), np.median(sizes),
            )
        else:
            logger.warning("  HDBSCAN: NO clusters found. All documents are outliers.")

        # Warn on degenerate output
        if n_clusters < 3:
            logger.warning(
                "  ⚠ Only %d clusters found — hyperparameters may need review "
                "(try lowering min_cluster_size).", n_clusters,
            )
        elif n_clusters > 25:
            logger.warning(
                "  ⚠ %d clusters found — possibly over-fragmented "
                "(try raising min_cluster_size).", n_clusters,
            )

        return hdbscan_model, labels

    # ------------------------------------------------------------------
    # Step 4 — BERTopic fit
    # ------------------------------------------------------------------

    def _fit_bertopic(
        self,
        texts: list[str],
        embeddings: np.ndarray,
        umap_5d: np.ndarray,
        hdbscan_model: Any,
    ) -> BERTopic:
        """Fit BERTopic with pre-computed UMAP and HDBSCAN.

        Key design choices:
        - CountVectorizer with ngram_range=(1,3) to capture multi-word flow
          theory concepts like "intrinsic motivation", "challenge skill balance".
        - Pre-computed UMAP/HDBSCAN are passed directly to BERTopic so it
          does NOT refit them. This gives us full control over the reduction
          and clustering steps.

        Returns:
            Fitted BERTopic model.
        """
        from bertopic import BERTopic
        from bertopic.representation import MaximalMarginalRelevance
        from sklearn.feature_extraction.text import CountVectorizer
        from umap import UMAP

        cfg = self.config
        cfg_rep = cfg.representation

        # CountVectorizer for c-TF-IDF: operates on raw text, not our tokens.
        # ngram_range=(1,3) captures unigrams through trigrams so flow theory
        # phrases like "intrinsic motivation" and "challenge skill balance"
        # appear as topic keywords naturally.
        #
        # Stopwords: merge sklearn's English stopwords with our custom academic
        # stopwords (config/stopwords/flow/stopwords.txt). The sklearn set misses
        # common function words that leak into c-TF-IDF on small corpora.
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        custom_stops: set[str] = set(ENGLISH_STOP_WORDS)
        # KNOWN ISSUE (kept for reproducibility of runs 65fb1dd7b268 / f8c3cb7fbe18):
        # this is the FLOW stop list for every corpus, not settings.paths.stopwords,
        # so a Wilden run's topic words are filtered with the flow list. Fixing it
        # changes Wilden's c-TF-IDF keywords; to be revisited in the methodology review.
        stopwords_path = CONFIG_DIR / "stopwords" / "flow" / "stopwords.txt"
        if not stopwords_path.exists():
            raise FileNotFoundError(f"BERTopic vectorizer stop list missing: {stopwords_path}")
        for line in stopwords_path.read_text(encoding="utf-8").splitlines():
            word = line.strip()
            if word and not word.startswith("#"):
                custom_stops.add(word)

        vectorizer = CountVectorizer(
            ngram_range=(1, 3),
            stop_words=list(custom_stops),
            min_df=2,
        )

        # Representation model: MMR for keyword diversity.
        # Without this, topic keywords cluster around synonyms rather than
        # capturing different facets of the topic.
        representation_models = []
        if cfg_rep.use_mmr:
            mmr = MaximalMarginalRelevance(
                diversity=cfg_rep.mmr_diversity,
                top_n_words=cfg_rep.top_n_words,
            )
            representation_models.append(mmr)

        # Create a "dummy" UMAP that returns pre-computed embeddings.
        # BERTopic expects a UMAP instance but we already did the reduction.
        # We pass our 5D UMAP output directly via the embeddings parameter
        # and use a passthrough UMAP (n_components matching our 5D output).
        # BERTopic's fit_transform with pre-computed embeddings skips UMAP internally.
        umap_model = UMAP(
            n_neighbors=cfg.umap.n_neighbors,
            n_components=cfg.umap.n_components,
            min_dist=cfg.umap.min_dist,
            metric=cfg.umap.metric,
            random_state=self.seed,
            n_jobs=1,
        )

        # Re-use the already-fitted HDBSCAN model
        hdbscan_for_bt = hdbscan_model

        topic_model = BERTopic(
            umap_model=umap_model,
            hdbscan_model=hdbscan_for_bt,
            vectorizer_model=vectorizer,
            representation_model=representation_models if representation_models else None,
            top_n_words=cfg_rep.top_n_words,
            verbose=False,
            calculate_probabilities=True,
        )

        # fit_transform with pre-computed embeddings.
        # BERTopic will use the embeddings for UMAP (which we already ran)
        # and HDBSCAN (which we already ran). It then computes c-TF-IDF.
        topic_model.fit_transform(texts, embeddings=embeddings)

        n_topics = len(set(topic_model.topics_)) - (1 if -1 in topic_model.topics_ else 0)
        logger.info("  BERTopic fitted: %d topics.", n_topics)

        return topic_model

    # ------------------------------------------------------------------
    # Step 5 — Outlier reduction
    # ------------------------------------------------------------------

    def _reduce_outliers(
        self,
        topic_model: BERTopic,
        texts: list[str],
        embeddings: np.ndarray,
    ) -> BERTopic:
        """Reassign outlier documents to nearest topics using distributions.

        Documents with topic=-1 (outliers) are given a second chance: if their
        probability of belonging to the nearest topic exceeds the threshold,
        they are reassigned. This reduces noise without forcing every document
        into a cluster.

        Returns:
            Updated BERTopic model with reduced outliers.
        """
        cfg_out = self.config.outlier_reduction
        n_before = sum(1 for t in topic_model.topics_ if t == -1)

        if n_before == 0:
            logger.info("  No outliers to reduce.")
            return topic_model

        # BERTopic's reduce_outliers with "distributions" strategy uses
        # pre-computed topic-document probability distributions.
        new_topics = topic_model.reduce_outliers(
            texts,
            topic_model.topics_,
            strategy=cfg_out.strategy,
            threshold=cfg_out.threshold,
        )
        topic_model.update_topics(
            texts,
            topics=new_topics,
            vectorizer_model=topic_model.vectorizer_model,
            representation_model=topic_model.representation_model,
        )

        n_after = sum(1 for t in topic_model.topics_ if t == -1)
        logger.info(
            "  Outlier reduction: %d → %d outliers (reassigned %d).",
            n_before, n_after, n_before - n_after,
        )
        return topic_model

    # ------------------------------------------------------------------
    # Step 6 — LLM labeling
    # ------------------------------------------------------------------

    def _generate_llm_labels(
        self, topic_model: BERTopic
    ) -> dict[int, str]:
        """Generate natural-language topic labels via Claude API.

        For each non-outlier topic, sends the top keywords and a representative
        abstract excerpt to Claude for labeling. Returns a dict of topic_id → label.

        Falls back gracefully if the API key is not set or the call fails.
        """
        cfg_llm = self.config.llm_labeling
        labels: dict[int, str] = {}

        try:
            import anthropic
            client = anthropic.Anthropic()
        except Exception as exc:
            logger.warning(
                "  LLM labeling skipped — Anthropic client unavailable: %s", exc
            )
            return labels

        topic_info = topic_model.get_topic_info()
        representative_docs = topic_model.get_representative_docs()

        for _, row in topic_info.iterrows():
            topic_id = int(row["Topic"])
            if topic_id == -1:
                continue  # skip outlier topic

            # Get top keywords for this topic
            topic_words = topic_model.get_topic(topic_id)
            if not topic_words:
                continue
            keywords_str = ", ".join(w for w, _ in topic_words[:10])

            # Get representative document excerpt (first 50 words)
            rep_docs = representative_docs.get(topic_id, [])
            excerpt = ""
            if rep_docs:
                words = rep_docs[0].split()[:50]
                excerpt = " ".join(words) + ("…" if len(rep_docs[0].split()) > 50 else "")

            try:
                response = client.messages.create(
                    model=cfg_llm.model,
                    max_tokens=cfg_llm.max_tokens,
                    system=(
                        "You are a research assistant specializing in organizational behavior, "
                        "psychology, and management science. You label research topics precisely "
                        "and concisely for academic literature reviews."
                    ),
                    messages=[{
                        "role": "user",
                        "content": (
                            "These are the top keywords from a topic cluster in a literature review "
                            "of papers citing Csikszentmihalyi's 1975 flow theory paper.\n"
                            f"Keywords: {keywords_str}\n"
                            f"Representative abstract excerpt: {excerpt}\n"
                            "Provide a concise academic label for this topic (4–7 words maximum).\n"
                            "Return only the label, nothing else."
                        ),
                    }],
                )
                label = response.content[0].text.strip().strip('"').strip("'")
                labels[topic_id] = label
                logger.info("  Topic %d → %r", topic_id, label)
            except Exception as exc:
                logger.warning("  LLM labeling failed for topic %d: %s", topic_id, exc)
                continue

        logger.info("  LLM labels generated for %d/%d topics.",
                    len(labels), len(topic_info[topic_info["Topic"] != -1]))
        return labels

    # ------------------------------------------------------------------
    # Step 7 — Build result
    # ------------------------------------------------------------------

    def _build_result(
        self,
        topic_model: BERTopic,
        texts: list[str],
        uids: list[str],
        years: list[int | None],
        umap_2d: np.ndarray,
        embeddings: np.ndarray,
        llm_labels: dict[int, str],
        run_id: str,
        output_dir: Path,
    ) -> BERTopicResult:
        """Assemble BERTopicResult from fitted model and metadata.

        Builds the doc_topics DataFrame with one row per document:
          uid, topic_id, topic_label_auto, topic_label_llm, topic_probability, is_outlier, year

        Also builds topic_keywords dict for JSON persistence.
        """
        topic_info = topic_model.get_topic_info()

        # Build auto labels: topic_id → "keyword1_keyword2_keyword3"
        auto_labels: dict[int, str] = {}
        for _, row in topic_info.iterrows():
            tid = int(row["Topic"])
            auto_labels[tid] = str(row.get("Name", f"Topic_{tid}"))

        # Document-topic assignments
        topics = topic_model.topics_
        probs = topic_model.probabilities_

        rows = []
        for i, uid in enumerate(uids):
            tid = int(topics[i])
            # Probability: for the assigned topic
            if probs is not None and probs.ndim == 2 and tid >= 0:
                prob = float(probs[i, tid])
            elif probs is not None and probs.ndim == 1:
                prob = float(probs[i])
            else:
                prob = 0.0

            rows.append({
                "uid": uid,
                "topic_id": tid,
                "topic_label_auto": auto_labels.get(tid, f"Topic_{tid}"),
                "topic_label_llm": llm_labels.get(tid, ""),
                "topic_probability": round(prob, 4),
                "is_outlier": tid == -1,
                "year": years[i],
            })

        doc_topics = pd.DataFrame(rows)

        # Topic keywords dict for JSON export
        topic_keywords: dict[int, dict[str, Any]] = {}
        for _, row in topic_info.iterrows():
            tid = int(row["Topic"])
            words = topic_model.get_topic(tid)
            kw_list = [w for w, _ in words] if words else []
            topic_keywords[tid] = {
                "label_auto": auto_labels.get(tid, ""),
                "label_llm": llm_labels.get(tid, ""),
                "keywords": kw_list,
                "size": int(row.get("Count", 0)),
            }

        config_dict = self.config.model_dump()

        return BERTopicResult(
            model=topic_model,
            topic_info=topic_info,
            doc_topics=doc_topics,
            embeddings_2d=umap_2d,
            embeddings_full=embeddings,
            config_used=config_dict,
            run_id=run_id,
            output_dir=output_dir,
            topic_keywords=topic_keywords,
        )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_outputs(result: BERTopicResult) -> None:
    """Write all BERTopic output artifacts to result.output_dir.

    Files written:
      bertopic_model/          — BERTopic native safetensors format
      doc_topics.parquet       — document-topic assignments
      topic_info.csv           — topic labels, sizes, keywords
      embeddings_2d.npy        — 2D UMAP coordinates for visualization
      topic_keywords.json      — {topic_id: {label, keywords, llm_label}}
      run_metadata.json        — config params + corpus hash + timestamp

    Args:
        result: BERTopicResult from BERTopicModel.fit().
    """
    out_dir = result.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # BERTopic native save (safetensors format)
    model_dir = out_dir / "bertopic_model"
    result.model.save(str(model_dir), serialization="safetensors", save_ctfidf=True)
    logger.info("Saved BERTopic model: %s", model_dir)

    # Document-topic assignments (Parquet)
    doc_path = out_dir / "doc_topics.parquet"
    result.doc_topics.to_parquet(doc_path, index=False)
    logger.info("Saved doc_topics: %s", doc_path)

    # Topic info CSV
    info_path = out_dir / "topic_info.csv"
    result.topic_info.to_csv(info_path, index=False)
    logger.info("Saved topic_info: %s", info_path)

    # 2D embeddings
    emb_path = out_dir / "embeddings_2d.npy"
    np.save(emb_path, result.embeddings_2d)
    logger.info("Saved 2D embeddings: %s", emb_path)

    # Topic keywords JSON
    kw_path = out_dir / "topic_keywords.json"
    # JSON keys must be strings
    kw_serializable = {str(k): v for k, v in result.topic_keywords.items()}
    kw_path.write_text(json.dumps(kw_serializable, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved topic_keywords: %s", kw_path)

    # Run metadata
    import datetime
    meta = {
        "run_id": result.run_id,
        "config": result.config_used,
        "n_documents": len(result.doc_topics),
        "n_topics": len(result.topic_info[result.topic_info["Topic"] != -1]),
        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    meta_path = out_dir / "run_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved run_metadata: %s", meta_path)
