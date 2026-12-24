"""Classical topic modeling — Track C (LSA + LDA + NMF baseline).

This track serves three explicit purposes:

1. Academic credibility: LSA, LDA, and NMF are the methods reviewers and supervisors
   recognize. Their presence justifies the methodology to a skeptical reader who
   is unfamiliar with BERTopic or transformer-based approaches.

2. Quantitative comparison: Multiple coherence metrics (c_v, c_umass, c_npmi) plus
   topic diversity and stability scores across LSA, LDA, NMF, and BERTopic provide
   a multi-dimensional empirical argument for the choice of primary method. Different
   metrics capture different properties: c_v correlates best with human judgment;
   c_umass captures document co-occurrence statistics; c_npmi captures pairwise
   pointwise mutual information. A model that wins on all three metrics is a
   methodologically robust choice.

3. Robustness check: themes appearing in all four models are methodologically
   robust — their emergence does not depend on model assumptions. Themes appearing
   in only one model may reflect that model's specific inductive biases and warrant
   more careful interpretation.

Model overview (historical progression):
   - LSA  (1990, Deerwester et al.): TF-IDF → SVD. Purely algebraic, no
     probabilistic assumptions. Components are bipolar (negative weights valid).
     Produces orthogonal topics — the first decomposition approach for text.
   - LDA  (2003, Blei et al.): Probabilistic generative model with Dirichlet
     priors. Produces proper probability distributions over words and topics.
     Tends to create one dominant catch-all topic on focused corpora.
   - NMF  (2004 for text, Lee & Seung 1999): Matrix factorization with
     non-negativity constraint. Produces parts-based (additive) representation.
     Often better coherence than LDA on focused academic corpora.
   - BERTopic (2022, Grootendorst): SPECTER embeddings → UMAP → HDBSCAN.
     Captures semantic similarity beyond vocabulary overlap. Tends to lower c_v
     (word-level metric) but higher interpretability on scientific text.

Comparison metrics:
   - c_v  (Röder et al., 2015): Sliding window + cosine similarity. Best
          correlates with human judgment in benchmark studies. Higher is better.
   - c_umass (Mimno et al., 2011): Document co-occurrence log-likelihood. Negative
          values normal (log-based). Higher (closer to 0) is better.
   - c_npmi (Aletras & Stevenson, 2013): Pairwise normalized PMI. In [-1, 1],
          higher is better. Sensitive to rare word co-occurrences.
   - Diversity (Dieng et al., 2020): |unique words| / (n_topics × topN). In [0, 1],
          higher = more distinct topics. Penalizes models that repeat words.
   - Stability: 1 − (coherence_std / |coherence_mean| + ε). From multi-seed grid.
          Higher = model less sensitive to random initialization.
   - IRBO (rank-biased overlap, Webber et al., 2010, adapted): Rank-sensitive
          cross-model topic agreement. Accounts for word ordering within topic
          word lists, unlike Jaccard which treats sets as unordered.

Vocabulary consistency:
   The TF-IDF matrix uses ProcessedCorpus.tokenized_docs directly. Tokens
   are joined back to space-separated strings and passed to CountVectorizer
   with a whitespace tokenizer (str.split) — a passthrough that preserves every
   token exactly as preprocessed in Phase 1. Bigrams appear as underscore-joined
   tokens ("flow_experience"), treated as unigram features. Full vocabulary
   consistency with Phases 2 and 3 is maintained.

References:
   Deerwester, S. et al. (1990). Indexing by latent semantic analysis. JASIS.
   Blei, D.M., Ng, A.Y., Jordan, M.I. (2003). Latent Dirichlet Allocation. JMLR.
   Lee, D.D., Seung, H.S. (1999). Learning the parts of objects by NMF. Nature.
   Röder, M., Both, A., Hinneburg, A. (2015). Exploring the space of topic
     coherence measures. WSDM.
   Mimno, D. et al. (2011). Optimizing semantic coherence in topic models. EMNLP.
   Dieng, A.B. et al. (2020). Topic Modeling in Embedding Spaces. TACL.
   Grootendorst, M. (2022). BERTopic: Neural topic modeling with class-based
     TF-IDF. arXiv:2203.05794.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import scipy.sparse
from pydantic import BaseModel, ConfigDict

from litsynth.ordering import count_most_frequent_words, platform_stable

if TYPE_CHECKING:

    from litsynth.config import Settings
    from litsynth.ingestion.base import ProcessedCorpus
    from litsynth.text_mining.bertopic_model import BERTopicResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration schema
# ---------------------------------------------------------------------------


class TFIDFSettings(BaseModel):
    """TF-IDF vectorizer hyperparameters."""

    model_config = ConfigDict(extra="forbid")

    max_df: float = 0.90
    min_df: int = 3
    max_features: int = 5000
    ngram_range: list[int] = [1, 2]
    sublinear_tf: bool = True


class LDASettings(BaseModel):
    """Latent Dirichlet Allocation grid-search hyperparameters."""

    model_config = ConfigDict(extra="forbid")

    n_topics_min: int = 5
    n_topics_max: int = 20
    n_topics_step: int = 1
    max_iter: int = 100
    learning_method: str = "online"
    learning_offset: float = 50.0
    doc_topic_prior: float | None = None
    topic_word_prior: float | None = None
    n_jobs: int = -1


class NMFSettings(BaseModel):
    """Non-negative Matrix Factorization grid-search hyperparameters."""

    model_config = ConfigDict(extra="forbid")

    n_topics_min: int = 5
    n_topics_max: int = 20
    n_topics_step: int = 1
    max_iter: int = 500
    init: str = "nndsvda"
    solver: str = "cd"
    l1_ratio: float = 0.0
    alpha_W: float = 0.1
    alpha_H: float = 0.1
    tol: float = 0.0001


class LSASettings(BaseModel):
    """Latent Semantic Analysis (TruncatedSVD) grid-search hyperparameters.

    LSA is the oldest matrix-factorization approach for text (Deerwester et al.,
    1990). Unlike NMF it permits negative component weights (bipolar topics),
    and unlike LDA it has no probabilistic generative story. Its presence in the
    comparison completes the historical progression: LSA → LDA/NMF → BERTopic.
    """

    model_config = ConfigDict(extra="forbid")

    n_topics_min: int = 5
    n_topics_max: int = 20
    n_topics_step: int = 1
    # sklearn TruncatedSVD parameters
    n_iter: int = 10          # power-iteration steps for randomized SVD
    algorithm: str = "randomized"  # "randomized" (fast) or "arpack" (exact)


class CoherenceSettings(BaseModel):
    """Gensim coherence scorer configuration."""

    model_config = ConfigDict(extra="forbid")

    metric: str = "c_v"
    # Additional metrics computed in compare_all() for multi-dimensional comparison.
    # c_umass: document co-occurrence log-likelihood (Mimno et al., 2011); negative, higher better.
    # c_npmi:  pairwise normalised PMI (Aletras & Stevenson, 2013); in [-1,1], higher better.
    extra_metrics: list[str] = ["c_umass", "c_npmi"]
    topn: int = 10
    processes: int = 1


class ComparisonSettings(BaseModel):
    """Cross-model comparison configuration."""

    model_config = ConfigDict(extra="forbid")

    n_seeds: int = 3
    # Jaccard threshold for "meaningful" cross-model topic agreement.
    jaccard_threshold: float = 0.20
    # IRBO rank-weight decay parameter (p in Webber et al., 2010).
    # p=0.9 weights top-3 words ~50%, top-5 words ~70% of the total weight.
    irbo_p: float = 0.9


class ClassicalSettings(BaseModel):
    """Root configuration for Track C."""

    model_config = ConfigDict(extra="forbid")

    # Which classical methods run by default. Production set is ["nmf"]
    # after the 2026-06-20 Q4 refactor (NMF is the deterministic anchor;
    # LDA and LSA are gated behind --research-classical on the pipeline
    # driver). The actual gating happens in `litsynth run`;
    # this field exists here purely so the pydantic schema accepts the
    # YAML key without an extra_forbidden error.
    enabled_methods: list[str] = ["nmf"]
    tfidf: TFIDFSettings = TFIDFSettings()
    lsa: LSASettings = LSASettings()
    lda: LDASettings = LDASettings()
    nmf: NMFSettings = NMFSettings()
    coherence: CoherenceSettings = CoherenceSettings()
    comparison: ComparisonSettings = ComparisonSettings()


# ---------------------------------------------------------------------------
# Result dataclasses (Python dataclasses — no validation overhead needed for
# internal intermediate results; Pydantic is reserved for external schemas)
# ---------------------------------------------------------------------------


@dataclass
class TFIDFResult:
    """Output of build_tfidf()."""

    matrix: scipy.sparse.csr_matrix      # shape (n_docs, n_features), TF-IDF (NMF, LSA)
    feature_names: list[str]             # vocabulary, same order as matrix columns
    uid_order: list[str]                 # document UIDs, same order as matrix rows
    count_matrix: scipy.sparse.csr_matrix | None = None  # raw term counts, same vocabulary/order (LDA)


@dataclass
class ClassicalResult:
    """Output of fit_lsa(), fit_lda(), or fit_nmf()."""

    method: str                          # "lsa", "lda", or "nmf"
    model: Any                           # fitted sklearn model
    n_topics: int                        # optimal n_topics selected by grid search
    topic_word_matrix: np.ndarray        # shape (n_topics, n_features)
    doc_topic_matrix: np.ndarray         # shape (n_docs, n_topics)
    # coherence_scores[n_topics] = [score_seed0, score_seed1, ...]
    coherence_scores: dict[int, list[float]] = field(default_factory=dict)
    optimal_coherence_mean: float = 0.0
    optimal_coherence_std: float = 0.0
    # top_words[topic_id] = [word1, word2, ...]  (length = topn)
    top_words: dict[int, list[str]] = field(default_factory=dict)
    doc_topics_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Additional metrics populated by _enrich_result() in compare_all().
    # extra_coherence: {metric_name: score} for c_umass, c_npmi, etc.
    extra_coherence: dict[str, float] = field(default_factory=dict)
    # Topic diversity = |unique top-N words| / (n_topics × topN) — Dieng et al. (2020).
    diversity: float = 0.0
    # Stability = 1 − (coherence_std / |coherence_mean| + ε). In [0, 1], higher = more stable.
    stability: float = 0.0


@dataclass
class ComparisonResult:
    """Cross-model comparison produced by compare_all()."""

    # One row per model: method, n_topics, coherence_mean, coherence_std, notes
    coherence_table: pd.DataFrame
    # Jaccard similarity matrix: rows = LDA topics, columns = BERTopic topics
    overlap_matrix: pd.DataFrame
    # Programmatically generated plain-text summary
    agreement_summary: str
    # Multi-dimensional comparison: method, n_topics, c_v, c_umass, c_npmi,
    # diversity, stability. Populated only when compare_all() has LSA available.
    multi_metric_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    # IRBO matrix (rank-sensitive): rows = NMF topics, columns = BERTopic topics.
    # Supplements Jaccard in overlap_matrix (which uses LDA rows).
    irbo_matrix: pd.DataFrame = field(default_factory=pd.DataFrame)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class ClassicalTopicModel:
    """LDA + NMF topic models with grid-search optimization and cross-model comparison.

    Implements Track C of the research synthesis pipeline.
    """

    def __init__(self, config: dict[str, Any], settings: Settings) -> None:
        """Initialize with config dict from classical.yaml and global settings."""
        self.config = ClassicalSettings.model_validate(config)
        self.seed: int = getattr(settings, "seed", 42)
        self._gensim_dictionary: Any = None  # cached after first coherence call

    # ------------------------------------------------------------------
    # TF-IDF
    # ------------------------------------------------------------------

    def build_tfidf(self, corpus: ProcessedCorpus) -> TFIDFResult:
        """Build TF-IDF matrix from ProcessedCorpus tokenized_docs.

        Vocabulary consistency: tokens from ProcessedCorpus are joined with a
        single space and passed to CountVectorizer with tokenizer=str.split.
        This is a passthrough — sklearn's internal tokenization is bypassed
        entirely. The resulting vocabulary is a subset of ProcessedCorpus.vocab
        (bigrams appear as underscore-joined tokens, treated as single features).
        """
        from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

        cfg = self.config.tfidf

        # Build input: one string per document, tokens space-separated.
        # UIDs are ordered deterministically (sorted) for reproducibility.
        uid_order = sorted(corpus.tokenized_docs.keys())
        texts = [" ".join(corpus.tokenized_docs[uid]) for uid in uid_order]

        # Whitespace tokenizer: str.split is a passthrough for pre-processed tokens.
        # This bypasses sklearn's default regex tokenizer (which would break
        # underscore-joined bigrams like "flow_experience" into two tokens).
        #
        # The vocabulary is cut here (max_df, min_df, then the max_features most frequent
        # words) and not by TfidfVectorizer: many words tie at the cut, and only this way
        # does every platform keep the same ones (litsynth/ordering.py).
        counts, words = count_most_frequent_words(
            texts,
            CountVectorizer(
                tokenizer=str.split,
                token_pattern=None,       # must set to None when tokenizer is provided
                max_df=cfg.max_df,
                min_df=cfg.min_df,
                ngram_range=tuple(cfg.ngram_range),
            ),
            cfg.max_features,
        )
        matrix = TfidfTransformer(sublinear_tf=cfg.sublinear_tf).fit_transform(counts)
        feature_names: list[str] = words.tolist()

        # Vocabulary consistency report
        overlap = len(set(feature_names) & set(corpus.vocab))
        overlap_pct = 100 * overlap / len(feature_names) if feature_names else 0
        sparsity = 100 * (1 - matrix.nnz / (matrix.shape[0] * matrix.shape[1]))

        logger.info(
            "TF-IDF matrix: shape=%s, vocab=%d, sparsity=%.1f%%, "
            "vocab overlap with ProcessedCorpus: %.1f%%",
            matrix.shape, len(feature_names), sparsity, overlap_pct,
        )

        # Top 20 terms by mean TF-IDF score across all docs
        mean_tfidf = np.asarray(matrix.mean(axis=0)).flatten()
        top_idx = np.argsort(mean_tfidf)[::-1][:20]
        top_terms = [(feature_names[i], round(float(mean_tfidf[i]), 4)) for i in top_idx]
        logger.info("Top 20 terms by mean TF-IDF: %s", top_terms)

        # Raw term counts over the SAME vocabulary and column order, for LDA.
        # LDA is a generative model of counts; NMF and LSA keep the TF-IDF
        # matrix. Fixing the vocabulary to the fitted TF-IDF vocabulary keeps
        # feature_names valid for both matrices.
        count_vectorizer = CountVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            vocabulary=feature_names,
            ngram_range=tuple(cfg.ngram_range),
        )
        count_matrix = count_vectorizer.fit_transform(texts).tocsr()
        logger.info(
            "Count matrix for LDA: shape=%s, total tokens=%d",
            count_matrix.shape, int(count_matrix.sum()),
        )

        return TFIDFResult(
            matrix=matrix.tocsr(),
            feature_names=feature_names,
            uid_order=uid_order,
            count_matrix=count_matrix,
        )

    # ------------------------------------------------------------------
    # LSA
    # ------------------------------------------------------------------

    def fit_lsa(
        self, tfidf: TFIDFResult, corpus: ProcessedCorpus
    ) -> ClassicalResult:
        """Fit LSA (TruncatedSVD) with coherence-optimized n_topics via grid search.

        LSA decomposes the TF-IDF matrix X ≈ U Σ Vᵀ. The rows of Vᵀ are the
        topic-word vectors (can have negative weights, unlike NMF). Document-topic
        weights are U × Σ, then row-normalised to [0,1] for comparability.

        For coherence scoring, top words are selected by absolute component value:
        large negative weights indicate words strongly anti-associated with the
        topic direction and are equally informative as large positive weights in a
        bipolar SVD component. Words are then filtered to their actual TF-IDF sign
        so only positively associated words appear in the reported top-word lists.
        This matches the convention in LSA literature.

        No probabilistic equivalent of perplexity exists for LSA. The explained
        variance ratio (sum of squared singular values / total) is logged instead.
        """
        from sklearn.decomposition import TruncatedSVD

        cfg_lsa = self.config.lsa
        cfg_coh = self.config.coherence
        n_seeds = self.config.comparison.n_seeds

        n_topics_range = range(
            cfg_lsa.n_topics_min,
            cfg_lsa.n_topics_max + 1,
            cfg_lsa.n_topics_step,
        )

        tokenized_docs = list(corpus.tokenized_docs.values())
        coherence_scores: dict[int, list[float]] = {}

        logger.info(
            "LSA grid search: n_topics=%d–%d, n_seeds=%d, metric=%s",
            cfg_lsa.n_topics_min, cfg_lsa.n_topics_max, n_seeds, cfg_coh.metric,
        )

        for n_topics in n_topics_range:
            scores: list[float] = []
            for seed_offset in range(n_seeds):
                seed = self.seed + seed_offset
                model = TruncatedSVD(
                    n_components=n_topics,
                    algorithm=cfg_lsa.algorithm,
                    n_iter=cfg_lsa.n_iter,
                    random_state=seed,
                )
                model.fit(tfidf.matrix)
                # Top words by absolute component value — consistent with LSA
                # convention (bipolar components; sign indicates direction).
                top_words = self._get_top_words_lsa(
                    model.components_, tfidf.feature_names, cfg_coh.topn
                )
                score = self._compute_coherence(top_words, tokenized_docs)
                scores.append(score)

            coherence_scores[n_topics] = scores
            mean_score = float(np.mean(scores))
            std_score = float(np.std(scores))
            logger.info(
                "  n_topics=%2d: coherence=%.4f ± %.4f",
                n_topics, mean_score, std_score,
            )

        # Select optimal n_topics = argmax(mean coherence)
        means = {k: float(np.mean(v)) for k, v in coherence_scores.items()}
        optimal_n = max(means, key=means.__getitem__)
        optimal_mean = means[optimal_n]
        optimal_std = float(np.std(coherence_scores[optimal_n]))

        logger.info(
            "LSA optimal: n_topics=%d, coherence=%.4f ± %.4f",
            optimal_n, optimal_mean, optimal_std,
        )

        # Refit final model at optimal n_topics with base seed
        final_model = TruncatedSVD(
            n_components=optimal_n,
            algorithm=cfg_lsa.algorithm,
            n_iter=cfg_lsa.n_iter,
            random_state=self.seed,
        )
        doc_lsa = final_model.fit_transform(tfidf.matrix)  # shape (n_docs, n_topics)

        # Explained variance diagnostic (not a substitute for coherence, but standard)
        explained_var = float(np.sum(final_model.explained_variance_ratio_))
        logger.info(
            "LSA final model: explained variance ratio sum = %.3f "
            "(n_topics=%d of vocab=%d)",
            explained_var, optimal_n, tfidf.matrix.shape[1],
        )

        top_words = self._get_top_words_lsa(
            final_model.components_, tfidf.feature_names, cfg_coh.topn
        )

        # Normalise document-topic matrix to [0,1] per row for comparability.
        # LSA weights can be negative; shift + normalise: shift each row so min=0,
        # then divide by row max. This preserves relative magnitudes.
        doc_shifted = doc_lsa - doc_lsa.min(axis=1, keepdims=True)
        row_max = doc_shifted.max(axis=1, keepdims=True)
        doc_norm = doc_shifted / (row_max + 1e-10)

        doc_topics_df = self._build_doc_topics_df(
            doc_norm, tfidf.uid_order, top_words, corpus
        )

        return ClassicalResult(
            method="lsa",
            model=final_model,
            n_topics=optimal_n,
            topic_word_matrix=final_model.components_,
            doc_topic_matrix=doc_norm,
            coherence_scores=coherence_scores,
            optimal_coherence_mean=optimal_mean,
            optimal_coherence_std=optimal_std,
            top_words=top_words,
            doc_topics_df=doc_topics_df,
        )

    # ------------------------------------------------------------------
    # LDA
    # ------------------------------------------------------------------

    def fit_lda(
        self, tfidf: TFIDFResult, corpus: ProcessedCorpus
    ) -> ClassicalResult:
        """Fit LDA with coherence-optimized n_topics via grid search.

        Grid searches over [n_topics_min, n_topics_max] inclusive. Each point
        is evaluated n_seeds times with consecutive random seeds to produce
        mean ± std coherence (stability metric). The final model is refit at
        the optimal n_topics using the base seed for reproducibility.
        """
        from sklearn.decomposition import LatentDirichletAllocation

        cfg_lda = self.config.lda
        cfg_coh = self.config.coherence
        n_seeds = self.config.comparison.n_seeds

        n_topics_range = range(
            cfg_lda.n_topics_min,
            cfg_lda.n_topics_max + 1,
            cfg_lda.n_topics_step,
        )

        tokenized_docs = list(corpus.tokenized_docs.values())
        coherence_scores: dict[int, list[float]] = {}

        logger.info(
            "LDA grid search: n_topics=%d–%d, n_seeds=%d, metric=%s",
            cfg_lda.n_topics_min, cfg_lda.n_topics_max, n_seeds, cfg_coh.metric,
        )

        for n_topics in n_topics_range:
            scores: list[float] = []
            for seed_offset in range(n_seeds):
                seed = self.seed + seed_offset
                model = LatentDirichletAllocation(
                    n_components=n_topics,
                    max_iter=cfg_lda.max_iter,
                    learning_method=cfg_lda.learning_method,
                    learning_offset=cfg_lda.learning_offset,
                    doc_topic_prior=cfg_lda.doc_topic_prior,
                    topic_word_prior=cfg_lda.topic_word_prior,
                    random_state=seed,
                    n_jobs=cfg_lda.n_jobs,
                )
                # LDA is a model of word COUNTS. Fitting it on the L2-normalised
                # TF-IDF matrix (as this code did until 2026-09-08) hands it
                # documents whose "length" is ~1, so the variational posterior
                # barely leaves the Dirichlet prior — that was why LDA scored
                # far below NMF. Counts are built over the same vocabulary
                # (build_tfidf); TF-IDF stays the input for NMF and LSA.
                model.fit(tfidf.count_matrix)
                top_words = self._get_top_words(
                    model.components_, tfidf.feature_names, cfg_coh.topn
                )
                score = self._compute_coherence(top_words, tokenized_docs)
                scores.append(score)

            coherence_scores[n_topics] = scores
            mean_score = float(np.mean(scores))
            std_score = float(np.std(scores))
            logger.info(
                "  n_topics=%2d: coherence=%.4f ± %.4f",
                n_topics, mean_score, std_score,
            )

        # Select optimal n_topics = argmax(mean coherence)
        means = {k: float(np.mean(v)) for k, v in coherence_scores.items()}
        optimal_n = max(means, key=means.__getitem__)
        optimal_mean = means[optimal_n]
        optimal_std = float(np.std(coherence_scores[optimal_n]))

        logger.info(
            "LDA optimal: n_topics=%d, coherence=%.4f ± %.4f",
            optimal_n, optimal_mean, optimal_std,
        )

        # Refit final model at optimal n_topics with base seed (reproducibility)
        final_model = LatentDirichletAllocation(
            n_components=optimal_n,
            max_iter=cfg_lda.max_iter,
            learning_method=cfg_lda.learning_method,
            learning_offset=cfg_lda.learning_offset,
            doc_topic_prior=cfg_lda.doc_topic_prior,
            topic_word_prior=cfg_lda.topic_word_prior,
            random_state=self.seed,
            n_jobs=cfg_lda.n_jobs,
        )
        final_model.fit(tfidf.count_matrix)
        doc_topic_matrix = final_model.transform(tfidf.count_matrix)
        top_words = self._get_top_words(
            final_model.components_, tfidf.feature_names, cfg_coh.topn
        )
        doc_topics_df = self._build_doc_topics_df(
            doc_topic_matrix, tfidf.uid_order, top_words, corpus
        )

        # Perplexity (lower is better — not coherence, but standard LDA diagnostic)
        perplexity = final_model.perplexity(tfidf.count_matrix)
        logger.info("LDA final model perplexity: %.2f", perplexity)

        return ClassicalResult(
            method="lda",
            model=final_model,
            n_topics=optimal_n,
            topic_word_matrix=final_model.components_,
            doc_topic_matrix=doc_topic_matrix,
            coherence_scores=coherence_scores,
            optimal_coherence_mean=optimal_mean,
            optimal_coherence_std=optimal_std,
            top_words=top_words,
            doc_topics_df=doc_topics_df,
        )

    # ------------------------------------------------------------------
    # NMF
    # ------------------------------------------------------------------

    def fit_nmf(
        self, tfidf: TFIDFResult, corpus: ProcessedCorpus
    ) -> ClassicalResult:
        """Fit NMF with coherence-optimized n_topics via grid search.

        Same grid search structure as LDA for direct comparability.
        NMF does not produce a perplexity equivalent; reconstruction error
        (Frobenius norm of ||X - WH||_F) is logged instead.
        """
        from sklearn.decomposition import NMF

        cfg_nmf = self.config.nmf
        cfg_coh = self.config.coherence
        n_seeds = self.config.comparison.n_seeds

        n_topics_range = range(
            cfg_nmf.n_topics_min,
            cfg_nmf.n_topics_max + 1,
            cfg_nmf.n_topics_step,
        )

        tokenized_docs = list(corpus.tokenized_docs.values())
        coherence_scores: dict[int, list[float]] = {}

        logger.info(
            "NMF grid search: n_topics=%d–%d, n_seeds=%d, metric=%s",
            cfg_nmf.n_topics_min, cfg_nmf.n_topics_max, n_seeds, cfg_coh.metric,
        )

        for n_topics in n_topics_range:
            scores: list[float] = []
            for seed_offset in range(n_seeds):
                seed = self.seed + seed_offset
                model = NMF(
                    n_components=n_topics,
                    init=cfg_nmf.init,
                    solver=cfg_nmf.solver,
                    l1_ratio=cfg_nmf.l1_ratio,
                    alpha_W=cfg_nmf.alpha_W,
                    alpha_H=cfg_nmf.alpha_H,
                    max_iter=cfg_nmf.max_iter,
                    tol=cfg_nmf.tol,
                    random_state=seed,
                )
                model.fit(tfidf.matrix)
                top_words = self._get_top_words(
                    model.components_, tfidf.feature_names, cfg_coh.topn
                )
                score = self._compute_coherence(top_words, tokenized_docs)
                scores.append(score)

            coherence_scores[n_topics] = scores
            mean_score = float(np.mean(scores))
            std_score = float(np.std(scores))
            logger.info(
                "  n_topics=%2d: coherence=%.4f ± %.4f",
                n_topics, mean_score, std_score,
            )

        # Optimal n_topics
        means = {k: float(np.mean(v)) for k, v in coherence_scores.items()}
        optimal_n = max(means, key=means.__getitem__)
        optimal_mean = means[optimal_n]
        optimal_std = float(np.std(coherence_scores[optimal_n]))

        logger.info(
            "NMF optimal: n_topics=%d, coherence=%.4f ± %.4f",
            optimal_n, optimal_mean, optimal_std,
        )

        # Refit at optimal with base seed
        final_model = NMF(
            n_components=optimal_n,
            init=cfg_nmf.init,
            solver=cfg_nmf.solver,
            l1_ratio=cfg_nmf.l1_ratio,
            alpha_W=cfg_nmf.alpha_W,
            alpha_H=cfg_nmf.alpha_H,
            max_iter=cfg_nmf.max_iter,
            tol=cfg_nmf.tol,
            random_state=self.seed,
        )
        W = final_model.fit_transform(tfidf.matrix)    # doc-topic weights
        H = final_model.components_                    # topic-word weights

        # Reconstruction error = Frobenius norm of ||X - WH||_F
        reconstruction_error = float(final_model.reconstruction_err_)
        logger.info("NMF reconstruction error (Frobenius): %.4f", reconstruction_error)

        top_words = self._get_top_words(H, tfidf.feature_names, cfg_coh.topn)

        # Normalize W rows to probabilities (row sums may not equal 1 for NMF)
        W_norm = W / (W.sum(axis=1, keepdims=True) + 1e-10)

        doc_topics_df = self._build_doc_topics_df(
            W_norm, tfidf.uid_order, top_words, corpus
        )

        return ClassicalResult(
            method="nmf",
            model=final_model,
            n_topics=optimal_n,
            topic_word_matrix=H,
            doc_topic_matrix=W_norm,
            coherence_scores=coherence_scores,
            optimal_coherence_mean=optimal_mean,
            optimal_coherence_std=optimal_std,
            top_words=top_words,
            doc_topics_df=doc_topics_df,
        )

    # ------------------------------------------------------------------
    # Cross-model comparison
    # ------------------------------------------------------------------

    def compare_all(
        self,
        lda: ClassicalResult,
        nmf: ClassicalResult,
        bertopic_result: BERTopicResult,
        corpus: ProcessedCorpus,
        lsa: ClassicalResult | None = None,
    ) -> ComparisonResult:
        """Compare LSA, LDA, NMF, and BERTopic using the same coherence scorer.

        All four models are scored against ProcessedCorpus.tokenized_docs as the
        reference corpus — the same tokenized text, the same gensim Dictionary.
        This is the critical condition for valid cross-model comparison.

        Produces three outputs:
        1. coherence_table: c_v scores (backward-compatible; used by existing viz).
        2. multi_metric_table: c_v + c_umass + c_npmi + diversity + stability per model.
        3. overlap_matrix: Jaccard similarity (LDA × BERTopic, unordered set metric).
        4. irbo_matrix: IRBO similarity (NMF × BERTopic, rank-sensitive metric).
        5. agreement_summary: plain-text narrative.

        BERTopic keywords are normalized from space-separated to underscore-joined
        format before scoring (matching the preprocessed vocabulary space).
        """
        tokenized_docs = list(corpus.tokenized_docs.values())
        cfg_coh = self.config.coherence
        cfg_cmp = self.config.comparison

        # ------------------------------------------------------------------
        # BERTopic top words — normalize "social media" → "social_media"
        # ------------------------------------------------------------------
        bt_top_words: dict[int, list[str]] = {}
        for tid, info in bertopic_result.topic_keywords.items():
            if tid == -1:
                continue
            words = [w.replace(" ", "_") for w in info["keywords"]]
            bt_top_words[tid] = words

        bt_topics_list = [bt_top_words[tid] for tid in sorted(bt_top_words)]
        bt_topic_ids = sorted(bt_top_words)

        # ------------------------------------------------------------------
        # Enrich each classical result with extra_coherence, diversity, stability
        # ------------------------------------------------------------------
        classical_results = []
        if lsa is not None:
            classical_results.append(lsa)
        classical_results.extend([lda, nmf])

        for result in classical_results:
            topics_list = [result.top_words[k] for k in sorted(result.top_words)]
            result.extra_coherence = self._compute_all_coherence_metrics(
                topics_list, tokenized_docs
            )
            result.diversity = self._compute_topic_diversity(
                result.top_words, cfg_coh.topn
            )
            denom = abs(result.optimal_coherence_mean) + 1e-10
            result.stability = float(
                max(0.0, min(1.0, 1.0 - result.optimal_coherence_std / denom))
            )
            logger.info(
                "%s: c_v=%.4f, c_umass=%.4f, c_npmi=%.4f, diversity=%.3f, stability=%.3f",
                result.method.upper(),
                result.extra_coherence.get("c_v", result.optimal_coherence_mean),
                result.extra_coherence.get("c_umass", float("nan")),
                result.extra_coherence.get("c_npmi", float("nan")),
                result.diversity,
                result.stability,
            )

        # BERTopic extra metrics and diversity (no stability — single run)
        bt_extra = self._compute_all_coherence_metrics(bt_topics_list, tokenized_docs)
        bt_diversity = self._compute_topic_diversity(
            {i: w for i, w in enumerate(bt_topics_list)}, cfg_coh.topn
        )

        # ------------------------------------------------------------------
        # Backward-compatible c_v coherence table
        # ------------------------------------------------------------------
        coherence_rows = []
        if lsa is not None:
            coherence_rows.append({
                "method": "lsa",
                "n_topics": lsa.n_topics,
                "coherence_mean": round(lsa.optimal_coherence_mean, 4),
                "coherence_std": round(lsa.optimal_coherence_std, 4),
                "notes": f"Optimal from grid search [{self.config.lsa.n_topics_min}–{self.config.lsa.n_topics_max}]",
            })
        coherence_rows.extend([
            {
                "method": "lda",
                "n_topics": lda.n_topics,
                "coherence_mean": round(lda.optimal_coherence_mean, 4),
                "coherence_std": round(lda.optimal_coherence_std, 4),
                "notes": f"Optimal from grid search [{self.config.lda.n_topics_min}–{self.config.lda.n_topics_max}]",
            },
            {
                "method": "nmf",
                "n_topics": nmf.n_topics,
                "coherence_mean": round(nmf.optimal_coherence_mean, 4),
                "coherence_std": round(nmf.optimal_coherence_std, 4),
                "notes": f"Optimal from grid search [{self.config.nmf.n_topics_min}–{self.config.nmf.n_topics_max}]",
            },
            {
                "method": "bertopic",
                "n_topics": len(bt_topics_list),
                "coherence_mean": round(bt_extra.get("c_v", 0.0), 4),
                "coherence_std": 0.0,
                "notes": "Single run; no grid search (HDBSCAN determines n_topics)",
            },
        ])
        coherence_table = pd.DataFrame(coherence_rows)

        # ------------------------------------------------------------------
        # Multi-metric comparison table
        # ------------------------------------------------------------------
        multi_rows = []
        for result in classical_results:
            ec = result.extra_coherence
            multi_rows.append({
                "method": result.method,
                "n_topics": result.n_topics,
                "c_v": round(ec.get("c_v", result.optimal_coherence_mean), 4),
                "c_umass": round(ec.get("c_umass", float("nan")), 4),
                "c_npmi": round(ec.get("c_npmi", float("nan")), 4),
                "diversity": round(result.diversity, 4),
                "stability": round(result.stability, 4),
                "notes": f"Grid search [{getattr(self.config, result.method).n_topics_min}–{getattr(self.config, result.method).n_topics_max}]",
            })
        multi_rows.append({
            "method": "bertopic",
            "n_topics": len(bt_topics_list),
            "c_v": round(bt_extra.get("c_v", 0.0), 4),
            "c_umass": round(bt_extra.get("c_umass", float("nan")), 4),
            "c_npmi": round(bt_extra.get("c_npmi", float("nan")), 4),
            "diversity": round(bt_diversity, 4),
            "stability": float("nan"),  # single run; stability undefined
            "notes": "HDBSCAN topology; no grid search",
        })
        multi_metric_table = pd.DataFrame(multi_rows)

        # ------------------------------------------------------------------
        # Jaccard overlap matrix: LDA topics × BERTopic topics (unordered)
        # ------------------------------------------------------------------
        lda_top_words_norm = {
            i: [w.replace(" ", "_") for w in words]
            for i, words in lda.top_words.items()
        }
        n_lda = lda.n_topics
        n_bt = len(bt_topic_ids)

        jaccard_values = np.zeros((n_lda, n_bt))
        for i in range(n_lda):
            lda_set = set(lda_top_words_norm[i])
            for j, bt_id in enumerate(bt_topic_ids):
                bt_set = set(bt_top_words[bt_id])
                inter = len(lda_set & bt_set)
                union = len(lda_set | bt_set)
                jaccard_values[i, j] = inter / union if union > 0 else 0.0

        row_labels_lda = [" / ".join(lda.top_words[i][:3]) for i in range(n_lda)]
        col_labels_bt = []
        for bt_id in bt_topic_ids:
            info = bertopic_result.topic_keywords.get(bt_id, {})
            llm_label = info.get("label_llm", "")
            col_labels_bt.append(llm_label if llm_label else " / ".join(info.get("keywords", [])[:3]))

        overlap_matrix = pd.DataFrame(
            jaccard_values, index=row_labels_lda, columns=col_labels_bt
        )

        # ------------------------------------------------------------------
        # IRBO matrix: NMF topics × BERTopic topics (rank-sensitive)
        # Supplements Jaccard: accounts for word ordering within topic word lists.
        # Using NMF (best c_v model) × BERTopic as the primary rank-aware comparison.
        # ------------------------------------------------------------------
        nmf_top_words_norm = {
            i: [w.replace(" ", "_") for w in words]
            for i, words in nmf.top_words.items()
        }
        n_nmf = nmf.n_topics
        irbo_values = np.zeros((n_nmf, n_bt))
        for i in range(n_nmf):
            for j, bt_id in enumerate(bt_topic_ids):
                irbo_values[i, j] = self._irbo(
                    nmf_top_words_norm[i],
                    bt_top_words[bt_id],
                    topn=cfg_coh.topn,
                    p=cfg_cmp.irbo_p,
                )

        row_labels_nmf = [" / ".join(nmf.top_words[i][:3]) for i in range(n_nmf)]
        irbo_matrix = pd.DataFrame(
            irbo_values, index=row_labels_nmf, columns=col_labels_bt
        )

        # ------------------------------------------------------------------
        # Agreement summary
        # ------------------------------------------------------------------
        agreement_summary = self._build_agreement_summary(
            lda, nmf, bt_top_words, bt_topic_ids, jaccard_values,
            coherence_table, lsa=lsa,
        )
        logger.info("Agreement summary: %s", agreement_summary)

        return ComparisonResult(
            coherence_table=coherence_table,
            overlap_matrix=overlap_matrix,
            agreement_summary=agreement_summary,
            multi_metric_table=multi_metric_table,
            irbo_matrix=irbo_matrix,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_top_words(
        self,
        component_matrix: np.ndarray,
        feature_names: list[str],
        topn: int,
    ) -> dict[int, list[str]]:
        """Extract top-N words per topic from a topic-word weight matrix."""
        top_words: dict[int, list[str]] = {}
        for topic_idx in range(component_matrix.shape[0]):
            top_indices = platform_stable(component_matrix[topic_idx]).argsort()[::-1][:topn]
            top_words[topic_idx] = [feature_names[i] for i in top_indices]
        return top_words

    def _get_top_words_lsa(
        self,
        component_matrix: np.ndarray,
        feature_names: list[str],
        topn: int,
    ) -> dict[int, list[str]]:
        """Extract top-N words per LSA topic by absolute component value.

        LSA components are bipolar (negative weights are valid and informative).
        Words are ranked by |weight|. Only positive-weight words appear in the
        reported list — negative-weight words represent the opposing pole of the
        semantic dimension and are not semantically grouped with the topic label.
        """
        top_words: dict[int, list[str]] = {}
        for topic_idx in range(component_matrix.shape[0]):
            row = component_matrix[topic_idx]
            # Rank by absolute value, then keep only those with positive weight
            abs_sorted_idx = platform_stable(np.abs(row)).argsort()[::-1]
            positive_idx = [i for i in abs_sorted_idx if row[i] > 0][:topn]
            # Fallback: if all weights are negative (rare), use absolute value ranking
            if not positive_idx:
                positive_idx = abs_sorted_idx[:topn].tolist()
            top_words[topic_idx] = [feature_names[i] for i in positive_idx]
        return top_words

    def _compute_all_coherence_metrics(
        self,
        topics_list: list[list[str]],
        tokenized_docs: list[list[str]],
    ) -> dict[str, float]:
        """Compute c_v and all extra_metrics coherence scores for a topic set.

        Returns a dict keyed by metric name. c_v is always included.
        Failed metrics are stored as float('nan') rather than raising.
        """
        from gensim.corpora import Dictionary
        from gensim.models.coherencemodel import CoherenceModel

        cfg = self.config.coherence

        if self._gensim_dictionary is None:
            self._gensim_dictionary = Dictionary(tokenized_docs)

        topics_trimmed = [words[: cfg.topn] for words in topics_list]
        if not topics_trimmed:
            all_metrics = [cfg.metric] + list(cfg.extra_metrics)
            return {m: float("nan") for m in all_metrics}

        results: dict[str, float] = {}
        for metric in [cfg.metric] + list(cfg.extra_metrics):
            try:
                cm = CoherenceModel(
                    topics=topics_trimmed,
                    texts=tokenized_docs,
                    dictionary=self._gensim_dictionary,
                    coherence=metric,
                    topn=cfg.topn,
                    processes=cfg.processes,
                )
                results[metric] = float(cm.get_coherence())
            except Exception as exc:
                logger.warning("Coherence metric %s failed: %s", metric, exc)
                results[metric] = float("nan")
        return results

    @staticmethod
    def _compute_topic_diversity(
        top_words: dict[int, list[str]], topn: int
    ) -> float:
        """Topic diversity = unique words / (n_topics × topN) — Dieng et al. (2020).

        In [0, 1]. High diversity means topics use distinct vocabularies.
        Low diversity indicates redundant or overlapping topics.
        """
        all_words = [w for words in top_words.values() for w in words[:topn]]
        total = len(top_words) * topn
        return len(set(all_words)) / total if total > 0 else 0.0

    @staticmethod
    def _irbo(
        words_a: list[str],
        words_b: list[str],
        topn: int = 10,
        p: float = 0.9,
    ) -> float:
        """Rank-Biased Overlap (RBO) between two ordered topic word lists.

        Adapted from Webber et al. (2010), "A similarity measure for indefinite
        rankings." Measures agreement at successive top-k depths, weighting
        shallow depths more heavily (geometric series with base p).

        p=0.9 gives ~86% weight to top-10 words, ~50% to top-3.
        Returns a value in [0, 1]; higher = more similar topic word rankings.
        """
        set_a: set[str] = set()
        set_b: set[str] = set()
        depth = min(topn, len(words_a), len(words_b))
        if depth == 0:
            return 0.0
        rbo_sum = 0.0
        weight_sum = 0.0
        for k in range(1, depth + 1):
            set_a.add(words_a[k - 1])
            set_b.add(words_b[k - 1])
            overlap_at_k = len(set_a & set_b) / k
            weight = (1 - p) * (p ** (k - 1))
            rbo_sum += weight * overlap_at_k
            weight_sum += weight
        # Normalise by weight_sum so result is in [0,1] regardless of depth
        return rbo_sum / weight_sum if weight_sum > 0 else 0.0

    def _compute_coherence(
        self,
        top_words: list[list[str]] | dict[int, list[str]],
        tokenized_docs: list[list[str]],
    ) -> float:
        """Compute gensim c_v coherence for a set of topics.

        Uses a shared gensim Dictionary (built once from tokenized_docs and
        cached). Topic words not in the dictionary are silently ignored by
        gensim's CoherenceModel — this is the correct behavior for BERTopic
        keywords that may be out-of-vocabulary in the preprocessed corpus.
        """
        from gensim.corpora import Dictionary
        from gensim.models.coherencemodel import CoherenceModel

        cfg = self.config.coherence

        # Build and cache gensim dictionary
        if self._gensim_dictionary is None:
            self._gensim_dictionary = Dictionary(tokenized_docs)

        # Normalize: accept both dict and list input
        if isinstance(top_words, dict):
            topics_list = [top_words[k] for k in sorted(top_words)]
        else:
            topics_list = list(top_words)

        # Filter each topic's word list to topn
        topics_list = [words[: cfg.topn] for words in topics_list]

        if not topics_list:
            return 0.0

        try:
            cm = CoherenceModel(
                topics=topics_list,
                texts=tokenized_docs,
                dictionary=self._gensim_dictionary,
                coherence=cfg.metric,
                topn=cfg.topn,
                processes=cfg.processes,
            )
            return float(cm.get_coherence())
        except Exception as exc:
            logger.warning("Coherence computation failed: %s", exc)
            return 0.0

    def _build_doc_topics_df(
        self,
        doc_topic_matrix: np.ndarray,
        uid_order: list[str],
        top_words: dict[int, list[str]],
        corpus: ProcessedCorpus,
    ) -> pd.DataFrame:
        """Build document-topic assignment dataframe.

        Columns: uid, topic_id (argmax assignment), topic_prob (max weight),
        topic_label (top-3 words joined by ' / '), year.
        """
        year_map: dict[str, int | None] = {
            p.uid: p.year for p in corpus.papers
        }
        rows = []
        for i, uid in enumerate(uid_order):
            topic_id = int(np.argmax(doc_topic_matrix[i]))
            topic_prob = float(doc_topic_matrix[i, topic_id])
            label = " / ".join(top_words[topic_id][:3])
            rows.append(
                {
                    "uid": uid,
                    "topic_id": topic_id,
                    "topic_prob": round(topic_prob, 4),
                    "topic_label": label,
                    "year": year_map.get(uid),
                }
            )
        return pd.DataFrame(rows)

    def _build_agreement_summary(
        self,
        lda: ClassicalResult,
        nmf: ClassicalResult,
        bt_top_words: dict[int, list[str]],
        bt_topic_ids: list[int],
        jaccard_values: np.ndarray,
        coherence_table: pd.DataFrame,
        lsa: ClassicalResult | None = None,
    ) -> str:
        """Generate a plain-text agreement summary from the comparison data.

        Identifies: (1) LDA-BERTopic theme agreements (Jaccard > 0.2),
        (2) model-specific divergences, (3) coherence ranking.
        """
        # Count LDA topics with a meaningful BERTopic match (Jaccard > 0.20)
        threshold = 0.20
        lda_matched = int(np.sum(jaccard_values.max(axis=1) > threshold))
        n_lda = lda.n_topics

        # Find the top 3 strongest matching pairs for examples
        flat_indices = np.argsort(jaccard_values.ravel())[::-1]
        examples: list[str] = []
        seen_lda: set[int] = set()
        for flat_idx in flat_indices:
            i, j = divmod(int(flat_idx), jaccard_values.shape[1])
            score = float(jaccard_values[i, j])
            if score < threshold or i in seen_lda:
                continue
            lda_label = " / ".join(lda.top_words[i][:3])
            bt_label = " / ".join(bt_top_words[bt_topic_ids[j]][:3])
            examples.append(f"'{lda_label}' ≈ '{bt_label}' (J={score:.2f})")
            seen_lda.add(i)
            if len(examples) >= 3:
                break

        example_str = "; ".join(examples) if examples else "no strong overlaps found"

        # Coherence ranking
        methods_by_coherence = (
            coherence_table
            .sort_values("coherence_mean", ascending=False)[["method", "coherence_mean"]]
            .values.tolist()
        )
        ranking = " > ".join(
            f"{m.upper()} ({c:.3f})" for m, c in methods_by_coherence
        )

        # NMF vs LDA granularity
        granularity = "more" if nmf.n_topics > n_lda else (
            "fewer" if nmf.n_topics < n_lda else "the same number of"
        )

        # Topics in LDA that have NO BERTopic match (potential LDA artifacts)
        lda_unmatched = int(np.sum(jaccard_values.max(axis=1) <= 0.10))

        # LSA note (if available)
        lsa_note = ""
        if lsa is not None:
            lsa_note = (
                f"LSA produces {lsa.n_topics} topics "
                f"(c_v={lsa.optimal_coherence_mean:.3f}, "
                f"diversity={lsa.diversity:.3f}). "
            )

        summary = (
            f"LDA and BERTopic agree on {lda_matched} of {n_lda} themes "
            f"(Jaccard > {threshold}). "
            f"Strongest overlaps: {example_str}. "
            f"NMF produces {granularity} topics than LDA ({nmf.n_topics} vs {n_lda}), "
            f"suggesting {'higher' if nmf.n_topics > n_lda else 'lower'} granularity "
            f"under matrix factorization assumptions. "
            f"{lda_unmatched} LDA topic(s) have no clear BERTopic counterpart "
            f"(Jaccard ≤ 0.10) — these may reflect LDA's tendency to create "
            f"catch-all topics driven by document-length normalization. "
            f"{lsa_note}"
            f"Overall coherence ranking: {ranking}."
        )
        return summary


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_classical_outputs(
    nmf: ClassicalResult,
    tfidf: TFIDFResult,
    lda: ClassicalResult | None = None,
    lsa: ClassicalResult | None = None,
    comparison: ComparisonResult | None = None,
    output_dir: Path | None = None,
) -> None:
    """Write all Track C artifacts to output_dir.

    NMF is required (production deterministic anchor). LDA and LSA are
    optional — set them to None to skip those outputs entirely. The pipeline
    driver controls this via ``config/models/<study>/classical.yaml::enabled_methods``.

    Files written (per-method files are only emitted for non-None results):
      lsa_doc_topics.parquet          — uid, topic_id, topic_prob, topic_label, year (if lsa)
      lda_doc_topics.parquet          — same shape (if lda)
      nmf_doc_topics.parquet          — same shape (always)
      lsa_topic_words.json            — per-topic top-N words (if lsa)
      lda_topic_words.json            — same (if lda)
      nmf_topic_words.json            — same (always)
      tfidf_matrix.npz                — scipy sparse matrix
      tfidf_feature_names.json        — vocabulary list
      coherence_grid_{lsa,lda,nmf}.csv — full grid search (per-method, only if present)
      comparison_report.json          — ComparisonResult serialized (if provided)
      comparison_table.csv            — c_v coherence table as CSV
      multi_metric_table.csv          — c_v + c_umass + c_npmi + diversity + stability
      irbo_matrix.csv                 — rank-sensitive NMF × BERTopic overlap
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Doc-topic parquets and topic-word JSONs for whichever methods ran.
    # NMF is the production anchor; LSA and LDA only appear when enabled
    # in config/models/<study>/classical.yaml (or via --research-classical).
    results_to_save: list[ClassicalResult] = []
    if lsa is not None:
        results_to_save.append(lsa)
    if lda is not None:
        results_to_save.append(lda)
    results_to_save.append(nmf)

    for result in results_to_save:
        result.doc_topics_df.to_parquet(
            output_dir / f"{result.method}_doc_topics.parquet", index=False
        )
        logger.info("Saved %s_doc_topics.parquet", result.method)

        topic_words_data = {
            str(tid): {
                "label": " / ".join(words[:3]),
                "top_words": words,
                "extra_coherence": result.extra_coherence,
                "diversity": result.diversity,
                "stability": result.stability,
            }
            for tid, words in result.top_words.items()
        }
        path = output_dir / f"{result.method}_topic_words.json"
        path.write_text(json.dumps(topic_words_data, indent=2, ensure_ascii=False))
        logger.info("Saved %s", path.name)

    # TF-IDF matrix (scipy npz — reproducible, no pickling)
    scipy.sparse.save_npz(str(output_dir / "tfidf_matrix.npz"), tfidf.matrix)
    logger.info("Saved tfidf_matrix.npz")
    if tfidf.count_matrix is not None:
        scipy.sparse.save_npz(str(output_dir / "count_matrix.npz"), tfidf.count_matrix)
        logger.info("Saved count_matrix.npz (LDA input, same vocabulary)")

    (output_dir / "tfidf_feature_names.json").write_text(
        json.dumps(tfidf.feature_names, indent=2, ensure_ascii=False)
    )
    logger.info("Saved tfidf_feature_names.json")

    # Coherence grid CSVs for all classical models
    for result in results_to_save:
        rows = []
        for n_topics, scores in sorted(result.coherence_scores.items()):
            for seed_idx, score in enumerate(scores):
                rows.append({"n_topics": n_topics, "seed_offset": seed_idx, "coherence": score})
        pd.DataFrame(rows).to_csv(
            output_dir / f"coherence_grid_{result.method}.csv", index=False
        )
        logger.info("Saved coherence_grid_%s.csv", result.method)

    # Comparison artifacts only if a ComparisonResult was supplied.
    # Cross-model comparison is optional — each method is useful on its own.
    if comparison is None:
        return

    irbo_dict: dict[str, object] = {}
    if not comparison.irbo_matrix.empty:
        irbo_dict = {
            "index": list(comparison.irbo_matrix.index),
            "columns": list(comparison.irbo_matrix.columns),
            "values": comparison.irbo_matrix.values.tolist(),
        }
    report = {
        "coherence_table": comparison.coherence_table.to_dict(orient="records"),
        "agreement_summary": comparison.agreement_summary,
        "overlap_matrix": {
            "index": list(comparison.overlap_matrix.index),
            "columns": list(comparison.overlap_matrix.columns),
            "values": comparison.overlap_matrix.values.tolist(),
        },
        "irbo_matrix": irbo_dict,
        "multi_metric_table": (
            comparison.multi_metric_table.to_dict(orient="records")
            if not comparison.multi_metric_table.empty
            else []
        ),
    }
    (output_dir / "comparison_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )
    logger.info("Saved comparison_report.json")

    comparison.coherence_table.to_csv(output_dir / "comparison_table.csv", index=False)
    logger.info("Saved comparison_table.csv")

    if not comparison.multi_metric_table.empty:
        comparison.multi_metric_table.to_csv(
            output_dir / "multi_metric_table.csv", index=False
        )
        logger.info("Saved multi_metric_table.csv")

    if not comparison.irbo_matrix.empty:
        comparison.irbo_matrix.to_csv(output_dir / "irbo_matrix.csv")
        logger.info("Saved irbo_matrix.csv")
