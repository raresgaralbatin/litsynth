"""Full method × embedding-model benchmark on the curated Csikszentmihalyi corpus.

Compares 10 topic-modelling configurations using standard topic-quality metrics
(c_v, c_npmi, u_mass coherence; topic-word diversity; Louvain stability for the
network method). Cooccurrence/classical methods are evaluated on the SAME
preprocessed corpus so the comparison is fair; the only thing that varies
across the 6 BERTopic rows is the SBERT embedding model.

Variants tested:

  Method          Embedding / config                Why included
  ---------------------------------------------------------------------------
  BERTopic        allenai-specter                   academic SoTA 2020 (current)
  BERTopic        allenai/specter2_base             academic SoTA 2024
  BERTopic        malteos/scincl                    citation-graph contrastive
  BERTopic        allenai/scibert_scivocab_uncased  older academic baseline
  BERTopic        all-mpnet-base-v2                 strong general-purpose
  BERTopic        all-MiniLM-L6-v2                  fast lightweight baseline
  Top2Vec         all-MiniLM-L6-v2                  BERTopic architectural competitor
                                                    (Angelov 2020; same embed→UMAP→
                                                     HDBSCAN core, integrated)
  CTM             all-MiniLM-L6-v2 + BoW            Bianchi 2021 — bridges LDA and
                                                    BERTopic via neural topic model
                                                    with frozen SBERT features
  LDA             gensim defaults, c_v-tuned        classical probabilistic
  NMF             scikit-learn, c_v-tuned           classical matrix-factorisation
  LSA             scikit-learn TruncatedSVD         classical SVD baseline
  Cooccurrence    PMI + Louvain on noun-phrases     network-based (not a topic
                                                    model strictly; reported as
                                                    reference, not ranked)

For every variant we report (when defined):
  n_topics, outlier_pct, coherence_c_v, coherence_c_npmi, coherence_u_mass,
  topic_diversity, fit_seconds.

For BERTopic we additionally bootstrap-rerun with 3 different random seeds and
report the std of n_topics + c_v to surface stochastic instability.

Outputs to ``data/benchmark/``:
  benchmark_methods.csv        — long-form: variant × metric
  benchmark_methods.md         — human-readable ranked report
  benchmark_methods.html       — Plotly scatter (c_v vs topic_diversity, point = variant)
  benchmark_methods.json       — raw record-per-variant for downstream use

Usage:
    python scripts/benchmarks/benchmark_methods.py --dataset flow
    python scripts/benchmarks/benchmark_methods.py --dataset wilden       # full reproduction
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from litsynth.datasets import dataset_choices, resolve_run_id
from litsynth.experiments import load_experiment_settings
from litsynth.paths import PROJECT_ROOT

TUNE_GRID = load_experiment_settings().bertopic_grid


logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
for noisy in ("gensim", "umap", "hdbscan", "sentence_transformers",
              "transformers", "huggingface_hub", "httpx", "BERTopic"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("bench")

# Shared with scripts/benchmarks/run_bertopic_variant.py — keeps grid + dataset paths
# consistent so the benchmark tuning matches the production variant tuning.

# BERTopic hyperparameters held fixed across embedding variants so the comparison
# isolates the embedding choice. Read from the production model file rather than
# typed here (2026-09-10): the shared-configuration run must use the setting the
# report describes (n_neighbors=50, min_cluster_size=20 since the seed sweep), and
# a value living in code would silently drift from it.
def _production_bertopic_fixed(model_dir: Path) -> dict[str, float]:
    import yaml
    with (model_dir / "bertopic.yaml").open() as fh:
        cfg = yaml.safe_load(fh)
    return {
        "umap_n_neighbors": int(cfg["umap"]["n_neighbors"]),
        "umap_n_components": int(cfg["umap"]["n_components"]),
        "umap_min_dist": float(cfg["umap"]["min_dist"]),
        "hdbscan_min_cluster_size": int(cfg["hdbscan"]["min_cluster_size"]),
        "hdbscan_min_samples": int(cfg["hdbscan"]["min_samples"]),
    }


# Filled in main() from the dataset's model directory (settings.paths.model_configs),
# so a Wilden benchmark uses the Wilden parameters.
BERTOPIC_FIXED: dict[str, float] = {}

# Embedding models — name + huggingface id + loader kind.
#
# loader_kind:
#   "sbert"          — use sentence_transformers.SentenceTransformer
#                      (works for models that have a sentence-transformer
#                       configuration, e.g. SPECTER/SPECTER2/all-MiniLM/mpnet).
#   "transformers"   — load via raw transformers.AutoModel + manual mean-pooling
#                      with attention mask + L2 normalisation. Required for
#                      models published as raw token-encoders (SciBERT, SciNCL)
#                      that don't ship a SentenceTransformer config; passing
#                      them straight to SentenceTransformer produces poorly-
#                      calibrated embeddings and downstream UMAP collapse.
EMBEDDING_VARIANTS: list[tuple[str, str, str]] = [
    ("specter (current)",   "allenai-specter",                          "sbert"),
    ("specter2",            "allenai/specter2_base",                    "sbert"),
    ("scincl",              "malteos/scincl",                           "transformers"),
    ("scibert",             "allenai/scibert_scivocab_uncased",         "transformers"),
    ("all-mpnet-base-v2",   "sentence-transformers/all-mpnet-base-v2",  "sbert"),
    ("all-MiniLM-L6-v2",    "sentence-transformers/all-MiniLM-L6-v2",   "sbert"),
]

# BERTopic re-runs per embedding for stability assessment.
# 30 seeds matches the BERTopic optimisation study (2024) recommendation
# and approaches the Antoniak & Mimno (2018) standard of 50 for word2vec
# bootstrap. With t-distribution and n=30, the 95 % CI half-width is
# ≈ 2.04 × SD/√30 ≈ 0.37 × SD — tight enough to resolve sub-0.02 c_v
# differences between embedding variants with high statistical power.
N_SEEDS_FOR_STABILITY = 30
SEEDS = [42, 1337, 2024, 7, 13, 100, 314, 271, 1000, 6_174,
         9_999, 1_618, 2_718, 1_414, 12_345,
         3, 17, 31, 97, 211, 521, 1093, 2_357, 5_711, 8_191,
         16_127, 32_771, 65_537, 131_071, 262_139]
TOPN_FOR_COHERENCE = 10


@dataclass
class VariantResult:
    method: str
    embedding: str | None
    # Headline (mean across seeds for BERTopic; single value otherwise).
    n_topics: int = 0
    outlier_pct: float = float("nan")
    coherence_c_v: float = float("nan")
    coherence_c_npmi: float = float("nan")
    coherence_u_mass: float = float("nan")
    topic_diversity: float = float("nan")
    fit_seconds: float = 0.0
    # Cross-seed dispersion for BERTopic; NaN for deterministic methods.
    n_topics_std: float = float("nan")
    c_v_std: float = float("nan")
    c_v_ci95_low:  float = float("nan")
    c_v_ci95_high: float = float("nan")
    c_v_median:    float = float("nan")
    n_seeds_run: int = 0
    # Per-seed c_v values — used by the markdown report to run paired
    # Wilcoxon signed-rank tests between embedding variants.
    c_v_per_seed: list[float] = field(default_factory=list)
    notes: str = ""


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def topic_diversity(top_words_per_topic: list[list[str]], topn: int = 10) -> float:
    """Dieng et al. 2020 — fraction of unique top-N words across all topics."""
    if not top_words_per_topic:
        return float("nan")
    flat = [w for tp in top_words_per_topic for w in tp[:topn]]
    if not flat:
        return float("nan")
    return len(set(flat)) / len(flat)


def _filter_topics_to_dict(
    top_words_per_topic: list[list[str]],
    dictionary,
    min_words_per_topic: int = 2,
) -> list[list[str]]:
    """Drop topic words not in the reference dictionary; drop topics with
    fewer than ``min_words_per_topic`` words left.

    Necessary because BERTopic's c-TF-IDF generates topic words from the raw
    document text (with its own tokenizer), but our coherence reference
    corpus is spaCy-lemmatised + bigram-joined. Topic words like
    "experiences" or "case study" won't appear in the dictionary even
    though "experience" and "case_study" do. Without filtering, gensim's
    CoherenceModel returns NaN because of unknown tokens. With filtering,
    we measure coherence on the SUBSET of topic words that overlap the
    reference vocabulary — fair across all embedding variants because
    every variant is filtered identically.
    """
    out = []
    for tp in top_words_per_topic:
        kept = [w for w in tp if w in dictionary.token2id]
        if len(kept) >= min_words_per_topic:
            out.append(kept)
    return out


def compute_coherences(
    top_words_per_topic: list[list[str]],
    tokenized_corpus: list[list[str]],
    dictionary,
) -> dict[str, float]:
    """All three standard coherence metrics in one go (gensim).

    c_v       — sliding-window NPMI, best human-judgement correlation.
    c_npmi    — bigram-style NPMI; correlates with c_v but cheaper.
    u_mass    — log-conditional-probability; older but widely reported.
    """
    from gensim.models.coherencemodel import CoherenceModel
    out: dict[str, float] = {}
    # Filter topic words to those present in the reference dictionary;
    # this avoids NaN when an embedding model's vocabulary doesn't perfectly
    # overlap with the lemma+bigram reference corpus.
    filtered = _filter_topics_to_dict(top_words_per_topic, dictionary)
    if not filtered:
        return {m: float("nan") for m in ("c_v", "c_npmi", "u_mass")}
    for metric in ("c_v", "c_npmi", "u_mass"):
        try:
            cm = CoherenceModel(
                topics=filtered,
                texts=tokenized_corpus,
                dictionary=dictionary,
                coherence=metric,
                topn=TOPN_FOR_COHERENCE,
                processes=1,
            )
            out[metric] = float(cm.get_coherence())
        except Exception as exc:
            log.warning("Coherence %s failed: %s", metric, exc)
            out[metric] = float("nan")
    return out


# ---------------------------------------------------------------------------
# Method evaluators
# ---------------------------------------------------------------------------

def _embed_with_transformers(
    model_id: str, texts: list[str], batch_size: int = 16,
) -> np.ndarray:
    """Mean-pooled, L2-normalised embeddings from raw HuggingFace transformers.

    Used for models that are published as token-level encoders only
    (SciBERT, SciNCL). Loading these through `sentence-transformers` produces
    poorly-calibrated outputs because the default pooling assumes a
    sentence-transformers head was trained; for raw encoders we must do the
    mean-pool ourselves (weighted by attention mask) and L2-normalise so
    cosine distance is well-behaved for UMAP downstream.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()
    all_embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True,
                            max_length=512, return_tensors="pt")
            out = model(**enc)
            # Mean-pool token states weighted by the attention mask
            mask = enc["attention_mask"].unsqueeze(-1).float()
            summed = (out.last_hidden_state * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            pooled = summed / counts
            # L2 normalise so UMAP's cosine metric is well-conditioned
            pooled = pooled / pooled.norm(p=2, dim=1, keepdim=True).clamp(min=1e-9)
            all_embs.append(pooled.cpu().numpy())
    return np.vstack(all_embs)


RUN_ID_FOR_CACHE: str | None = None   # set by main(); locates the run's own SPECTER embeddings


def _production_specter_embeddings(n_docs: int):
    """The SPECTER vectors the reported run used, if they are on disk for a corpus of n_docs.

    Two places are tried: the run's seed-sweep directory, which keeps a copy of the
    embeddings it was given, and the pipeline's shared cache, which holds whichever corpus
    was embedded last. Either is accepted only when its row count equals n_docs.
    Returns the array or None.
    """
    candidates = []
    if RUN_ID_FOR_CACHE:
        candidates.append(PROJECT_ROOT / "data" / "outputs" / RUN_ID_FOR_CACHE / "bertopic_stability" / "embeddings.npy")
    candidates.append(PROJECT_ROOT / "data" / "processed" / "embeddings_specter.npy")
    for path in candidates:
        if path.exists():
            arr = np.load(path)
            if arr.shape[0] == n_docs:
                log.info("  using the reported run's SPECTER embeddings: %s", path.relative_to(PROJECT_ROOT))
                return arr
    return None


def _production_vectorizer():
    """The production keyword vectoriser (src/litsynth/text_mining/bertopic_model.py): unigrams to
    trigrams over the raw text, sklearn English stop words plus the project stop list."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
    stops = set(ENGLISH_STOP_WORDS)
    sw = PROJECT_ROOT / "src" / "preprocessing" / "stopwords.txt"
    if sw.exists():
        stops.update(w for line in sw.read_text(encoding="utf-8").splitlines()
                     if (w := line.strip()) and not w.startswith("#"))
    return CountVectorizer(ngram_range=(1, 3), stop_words=list(stops), min_df=2)


def _fit_bertopic_like_production(embeddings, texts, nn: int, mc: int, ms: int, seed: int):
    """One BERTopic fit with the production settings the report describes.

    Aligned 2026-09-10 with src/litsynth/text_mining/bertopic_model.py and
    scripts/robustness/bertopic_stability_sweep.py: UMAP and HDBSCAN restricted to one thread
    (parallel execution reorders ties and makes a fixed seed non-deterministic — the
    property Section 4.6 of the report documents), the production keyword vectoriser,
    and the production outlier reassignment (topic distributions, threshold 0.1) so that
    the topic words are computed from the same assignments the pipeline reports.
    Returns (assignments_before_reassignment, assignments_after, top-N words per topic).
    """
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP
    umap_model = UMAP(n_neighbors=nn, n_components=BERTOPIC_FIXED["umap_n_components"],
                      min_dist=BERTOPIC_FIXED["umap_min_dist"], metric="cosine",
                      random_state=seed, n_jobs=1, verbose=False)
    hdbscan_model = HDBSCAN(min_cluster_size=mc, min_samples=ms, cluster_selection_method="eom",
                            prediction_data=True, core_dist_n_jobs=1)
    model = BERTopic(umap_model=umap_model, hdbscan_model=hdbscan_model,
                     vectorizer_model=_production_vectorizer(),
                     top_n_words=TOPN_FOR_COHERENCE, calculate_probabilities=False, verbose=False)
    raw_assignments, _ = model.fit_transform(texts, embeddings=embeddings)
    assignments = list(raw_assignments)
    try:
        assignments = model.reduce_outliers(texts, raw_assignments, strategy="distributions", threshold=0.1)
        model.update_topics(texts, topics=assignments, vectorizer_model=model.vectorizer_model)
    except Exception as exc:  # keep the raw assignment rather than lose the seed
        log.warning("  reduce_outliers failed (seed=%d): %s", seed, exc)
    topics = [[w for w, _ in model.get_topic(t)[:TOPN_FOR_COHERENCE]]
              for t in sorted(t for t in model.get_topics() if t != -1)]
    return list(raw_assignments), list(assignments), topics


def _aggregate_seed_runs(
    cv_runs: list[float],
    npmi_runs: list[float],
    umass_runs: list[float],
    div_runs: list[float],
    n_topics_runs: list[int],
    outlier_pct_runs: list[float],
    fit_time_runs: list[float],
) -> dict:
    """Compute mean / sample-std / t-distribution 95% CI / median over per-seed
    coherence scores. Returns a dict ready to spread into VariantResult fields.

    Sample std uses ddof=1 (Bessel's correction). The CI is computed with the
    t-distribution because n is small (30); the normal approximation would
    underestimate the CI width by ~3%.
    """
    cv_valid = np.array([c for c in cv_runs if not np.isnan(c)], dtype=float)
    n_valid = len(cv_valid)
    if n_valid >= 2:
        mean = float(np.mean(cv_valid))
        std = float(np.std(cv_valid, ddof=1))
        try:
            from scipy.stats import t as tdist
            tcrit = float(tdist.ppf(0.975, df=n_valid - 1))
        except ImportError:
            tcrit = 1.96
        half = tcrit * std / (n_valid ** 0.5)
        ci_low, ci_high = mean - half, mean + half
        median = float(np.median(cv_valid))
    else:
        mean = float(cv_valid[0]) if n_valid == 1 else float("nan")
        std = float("nan")
        ci_low = ci_high = median = mean

    return {
        "n_topics": int(round(float(np.mean(n_topics_runs)))) if n_topics_runs else 0,
        "outlier_pct": (round(float(np.nanmean(outlier_pct_runs)), 2)
                        if outlier_pct_runs else float("nan")),
        "coherence_c_v": round(mean, 4) if not np.isnan(mean) else float("nan"),
        "coherence_c_npmi": round(float(np.nanmean(npmi_runs)), 4)
                            if npmi_runs else float("nan"),
        "coherence_u_mass": round(float(np.nanmean(umass_runs)), 4)
                            if umass_runs else float("nan"),
        "topic_diversity": round(float(np.nanmean(div_runs)), 4)
                            if div_runs else float("nan"),
        "fit_seconds": round(sum(fit_time_runs), 1) if fit_time_runs else 0.0,
        "n_topics_std": round(
            float(np.std(n_topics_runs, ddof=1)) if len(n_topics_runs) > 1 else 0.0, 2),
        "c_v_std": round(std, 4) if not np.isnan(std) else float("nan"),
        "c_v_ci95_low": round(ci_low, 4) if not np.isnan(ci_low) else float("nan"),
        "c_v_ci95_high": round(ci_high, 4) if not np.isnan(ci_high) else float("nan"),
        "c_v_median": round(median, 4) if not np.isnan(median) else float("nan"),
        "n_valid": n_valid,
    }


TUNE_SEEDS = SEEDS[:5]          # seeds per grid cell during tuning
TUNE_MIN_SAMPLES = 5            # held at the production value; the least influential parameter
TUNE_COLLAPSE_K = 3             # a fit with at most this many topics has not segmented the corpus


def _tune_bertopic_params(
    embeddings: np.ndarray,
    texts: list[str],
    tokenized_corpus: list[list[str]],
    dictionary,
    embedding_name: str,
) -> tuple[int, int, int, list[dict]]:
    """Grid-search UMAP x HDBSCAN for one encoder, scoring every cell over several seeds.

    Each cell (n_neighbors, min_cluster_size) is fitted at TUNE_SEEDS seeds through the
    production path and scored on

        c_v x diversity x penalty(median K) x mean pairwise AMI between the seeds,

    the same rule as scripts/tuning/tune_bertopic_seedaware.py, so that the per-encoder design and
    the production setting are chosen by one criterion. A cell with any collapsed fit
    (K <= TUNE_COLLAPSE_K) is excluded: a configuration that segments the corpus at one seed
    and not at another is not a usable configuration. Returns the best (mc, nn, ms) and the
    full grid for the report.
    """
    from itertools import combinations, product

    from sklearn.metrics import adjusted_mutual_info_score as ami

    cells = list(product(TUNE_GRID["n_neighbors"], TUNE_GRID["min_cluster_size"]))
    log.info("  tuning grid: %d cells x %d seeds for %s", len(cells), len(TUNE_SEEDS), embedding_name)
    rows = []
    for i, (nn, mc) in enumerate(cells, start=1):
        Ks, cvs, divs, assigns = [], [], [], []
        try:
            for seed in TUNE_SEEDS:
                _, assignments, topics = _fit_bertopic_like_production(
                    embeddings, texts, nn, mc, TUNE_MIN_SAMPLES, seed)
                Ks.append(len(topics))
                coh = compute_coherences(topics, tokenized_corpus, dictionary)
                cvs.append(coh["c_v"]); divs.append(topic_diversity(topics))
                assigns.append(np.asarray(assignments))
            pair = [float(ami(a, b)) for a, b in combinations(assigns, 2)]
            k_med = float(np.median(Ks)); cv = float(np.nanmean(cvs)); dv = float(np.nanmean(divs))
            stab = float(np.mean(pair)) if pair else 1.0
            pen = 1.0 if 8 <= k_med <= 30 else (k_med / 8 if k_med < 8 else max(0.2, 30 / k_med))
            collapsed = int(sum(1 for k in Ks if k <= TUNE_COLLAPSE_K))
            score = (0 if np.isnan(cv) else cv) * (0 if np.isnan(dv) else dv) * pen * max(0.0, stab)
        except Exception as exc:
            k_med, cv, dv, stab, collapsed, score, Ks = 0, float("nan"), float("nan"), float("nan"), len(TUNE_SEEDS), 0, []
            log.warning("    [%d/%d] nn=%d mc=%d failed: %s", i, len(cells), nn, mc, exc)
        rows.append({"min_cluster_size": mc, "n_neighbors": nn, "min_samples": TUNE_MIN_SAMPLES,
                     "n_topics": k_med, "K_per_seed": Ks, "n_collapsed": collapsed,
                     "c_v": cv, "diversity": dv, "ami_pairwise": stab, "score": score})
        log.info("    [%2d/%d] nn=%-2d mc=%-2d K=%s collapsed=%d c_v=%.3f AMI=%.3f score=%.4f",
                 i, len(cells), nn, mc, Ks, collapsed, cv, stab, score)
    usable = [r for r in rows if r["n_collapsed"] == 0 and r["score"] > 0]
    pool = usable if usable else rows
    best = sorted(pool, key=lambda r: -r["score"])[0]
    log.info("  → tuned pick for %s: nn=%d mc=%d ms=%d  K=%s  c_v=%.3f  AMI=%.3f  score=%.4f  (%d usable cells)",
             embedding_name, best["n_neighbors"], best["min_cluster_size"], best["min_samples"],
             best["K_per_seed"], best["c_v"], best["ami_pairwise"], best["score"], len(usable))
    return (int(best["min_cluster_size"]), int(best["n_neighbors"]), int(best["min_samples"]), rows)


def eval_bertopic(
    embedding_name: str,
    embedding_id: str,
    loader_kind: str,
    texts: list[str],
    tokenized_corpus: list[list[str]],
    dictionary,
    tune_per_embedding: bool = False,
) -> VariantResult:

    log.info("[BERTopic] %s — %s (loader=%s, tune=%s)",
             embedding_name, embedding_id, loader_kind, tune_per_embedding)
    t0 = time.time()

    # Embed once (the expensive step) and reuse across all seeds.
    if loader_kind == "transformers":
        embeddings = _embed_with_transformers(embedding_id, texts)
    elif embedding_id == "allenai-specter" and _production_specter_embeddings(len(texts)) is not None:
        # The reported run's own SPECTER vectors, so the SPECTER row is fitted on exactly
        # what the pipeline used (2026-09-10).
        embeddings = _production_specter_embeddings(len(texts))
    else:  # sbert
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(embedding_id)
        embeddings = encoder.encode(
            texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True,
        )
    embed_time = time.time() - t0
    log.info("  embedded %d docs in %.1fs (shape=%s)",
             len(embeddings), embed_time, embeddings.shape)

    n_topics_runs: list[int] = []
    cv_runs:    list[float] = []
    npmi_runs:  list[float] = []
    umass_runs: list[float] = []
    div_runs:   list[float] = []
    fit_time_runs: list[float] = []
    outlier_pct_runs: list[float] = []

    # Pick hyperparameters: either the shared BERTOPIC_FIXED config (default,
    # used for embedding-only ablation) or grid-search per embedding (when
    # `tune_per_embedding=True`, used for the "each method puts its best
    # foot forward" comparison).
    if tune_per_embedding:
        best_mc, best_nn, best_ms, tune_grid = _tune_bertopic_params(
            embeddings, texts, tokenized_corpus, dictionary, embedding_name,
        )
        use_mc, use_nn, use_ms = best_mc, best_nn, best_ms
    else:
        use_mc = BERTOPIC_FIXED["hdbscan_min_cluster_size"]
        use_nn = BERTOPIC_FIXED["umap_n_neighbors"]
        use_ms = BERTOPIC_FIXED["hdbscan_min_samples"]
        tune_grid = None

    for seed in SEEDS[:N_SEEDS_FOR_STABILITY]:
        t_run = time.time()
        raw_assignments, assignments, topics = _fit_bertopic_like_production(
            embeddings, texts, use_nn, use_mc, use_ms, seed)
        coh = compute_coherences(topics, tokenized_corpus, dictionary)
        n_topics_runs.append(len(topics))
        cv_runs.append(coh["c_v"])
        npmi_runs.append(coh["c_npmi"])
        umass_runs.append(coh["u_mass"])
        div_runs.append(topic_diversity(topics))
        fit_time_runs.append(time.time() - t_run)
        n_total = len(raw_assignments)
        n_out = int(sum(1 for t in raw_assignments if t == -1))   # HDBSCAN's share, before reassignment
        outlier_pct_runs.append(100.0 * n_out / n_total if n_total else float("nan"))
        log.info("    seed=%-6d K=%2d c_v=%s outliers(raw)=%.1f%% (%.0fs)", seed, len(topics),
                 "nan" if np.isnan(coh["c_v"]) else f"{coh['c_v']:.3f}",
                 outlier_pct_runs[-1], fit_time_runs[-1])

    # Aggregate: mean/median/std/95% CI/etc. via the shared helper used by
    # Top2Vec and CTM, so all three methods compute statistics identically.
    agg = _aggregate_seed_runs(cv_runs, npmi_runs, umass_runs, div_runs,
                               n_topics_runs, outlier_pct_runs, fit_time_runs)

    return VariantResult(
        method="BERTopic",
        embedding=embedding_name,
        n_topics=agg["n_topics"],
        outlier_pct=agg["outlier_pct"],
        coherence_c_v=agg["coherence_c_v"],
        coherence_c_npmi=agg["coherence_c_npmi"],
        coherence_u_mass=agg["coherence_u_mass"],
        topic_diversity=agg["topic_diversity"],
        # BERTopic's fit_seconds includes the one-shot embedding cost on top
        # of the per-seed clustering — `_aggregate_seed_runs` only knows the
        # latter, so we add embed_time here.
        fit_seconds=round(embed_time + agg["fit_seconds"], 1),
        n_topics_std=agg["n_topics_std"],
        c_v_std=agg["c_v_std"],
        c_v_ci95_low=agg["c_v_ci95_low"],
        c_v_ci95_high=agg["c_v_ci95_high"],
        c_v_median=agg["c_v_median"],
        n_seeds_run=N_SEEDS_FOR_STABILITY,
        c_v_per_seed=[round(c, 4) for c in cv_runs],
        notes=(f"{N_SEEDS_FOR_STABILITY} seeds; embed once, fit per seed; "
               f"n_valid_for_coherence={agg['n_valid']}; K_per_seed={n_topics_runs}; "
               + (f"tuned params mc={use_mc}/nn={use_nn}/ms={use_ms}"
                  if tune_per_embedding else
                  f"shared params mc={use_mc}/nn={use_nn}/ms={use_ms}")),
    )


def eval_top2vec(
    texts: list[str],
    tokenized_corpus: list[list[str]],
    dictionary,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> VariantResult:
    """Top2Vec (Angelov 2020): joint document + word embedding + HDBSCAN.

    Architecturally similar to BERTopic (embeddings → UMAP → HDBSCAN) but
    integrates the embedding step into the model rather than treating it as
    an external pluggable stage. Included as the closest competitor to
    BERTopic per the 2024 Springer comparative study, which found BERTopic
    outperforms it by ~34% on clustering effectiveness — we test that on
    our flow-theory corpus directly.

    Stochastic via UMAP random_state; bootstrap over the same SEEDS used for
    BERTopic so the per-seed c_v list is *paired* with BERTopic variants in
    the Wilcoxon matrix.
    """
    try:
        from top2vec import Top2Vec
    except ImportError as exc:
        return VariantResult(method="Top2Vec", embedding=embedding_model,
                             notes=f"top2vec not installed: {exc}")

    log.info("[Top2Vec] embedding_model=%s", embedding_model)

    cv_runs, npmi_runs, umass_runs, div_runs = [], [], [], []
    n_topics_runs, fit_time_runs = [], []

    for seed in SEEDS[:N_SEEDS_FOR_STABILITY]:
        t_run = time.time()
        try:
            # Top2Vec's `umap_args` accepts a dict that is forwarded verbatim
            # to UMAP — including random_state. `min_count=2` keeps rare-word
            # vocabulary so coherence has more words to score against.
            model = Top2Vec(
                documents=texts,
                embedding_model=embedding_model,
                speed="learn", workers=4, min_count=2,
                umap_args={"n_neighbors": 15, "n_components": 5,
                           "metric": "cosine", "random_state": seed},
                verbose=False,
            )
            n_topics = model.get_num_topics()
            topic_words, _, _ = model.get_topics()
            topics = [list(w[:TOPN_FOR_COHERENCE]) for w in topic_words]
        except Exception as exc:
            log.warning("  Top2Vec seed=%d failed: %s", seed, exc)
            n_topics_runs.append(0)
            cv_runs.append(float("nan"))
            npmi_runs.append(float("nan"))
            umass_runs.append(float("nan"))
            div_runs.append(float("nan"))
            fit_time_runs.append(time.time() - t_run)
            continue
        coh = compute_coherences(topics, tokenized_corpus, dictionary)
        n_topics_runs.append(n_topics)
        cv_runs.append(coh["c_v"])
        npmi_runs.append(coh["c_npmi"])
        umass_runs.append(coh["u_mass"])
        div_runs.append(topic_diversity(topics))
        fit_time_runs.append(time.time() - t_run)
        log.info("  seed=%d K=%d c_v=%.3f (%.1fs)",
                 seed, n_topics, coh["c_v"], time.time() - t_run)

    agg = _aggregate_seed_runs(cv_runs, npmi_runs, umass_runs, div_runs,
                               n_topics_runs, [], fit_time_runs)
    return VariantResult(
        method="Top2Vec",
        embedding=embedding_model,
        n_topics=agg["n_topics"],
        outlier_pct=float("nan"),  # Top2Vec assigns all docs
        coherence_c_v=agg["coherence_c_v"],
        coherence_c_npmi=agg["coherence_c_npmi"],
        coherence_u_mass=agg["coherence_u_mass"],
        topic_diversity=agg["topic_diversity"],
        fit_seconds=agg["fit_seconds"],
        n_topics_std=agg["n_topics_std"],
        c_v_std=agg["c_v_std"],
        c_v_ci95_low=agg["c_v_ci95_low"],
        c_v_ci95_high=agg["c_v_ci95_high"],
        c_v_median=agg["c_v_median"],
        n_seeds_run=N_SEEDS_FOR_STABILITY,
        c_v_per_seed=[round(c, 4) for c in cv_runs],
        notes=f"{N_SEEDS_FOR_STABILITY} seeds; embedding={embedding_model}; "
              f"n_valid_for_coherence={agg['n_valid']}",
    )


def eval_ctm(
    texts: list[str],
    tokenized_corpus: list[list[str]],
    dictionary,
    contextual_model: str = "all-MiniLM-L6-v2",
    n_components: int = 10,
    num_epochs: int = 15,
) -> VariantResult:
    """CombinedTM (Bianchi et al. 2021): probabilistic neural topic model
    combining SBERT contextual embeddings with a bag-of-words decoder.

    Bridge between LDA and BERTopic: LDA-like generative formulation but
    augmented with frozen transformer embeddings as input features.
    Reported in the 2024 arXiv survey on probabilistic topic models with
    transformer embeddings as competitive with LDA at lower compute cost
    than BERTopic.

    Stochastic via torch seed; bootstrap with subset of SEEDS for runtime
    budget (CTM neural training is expensive — full 30 seeds would take
    ≈ 8h on this corpus).
    """
    try:
        import torch
        from contextualized_topic_models.models.ctm import CombinedTM
        from contextualized_topic_models.utils.data_preparation import (
            TopicModelDataPreparation,
        )
    except ImportError as exc:
        return VariantResult(method="CTM", embedding=contextual_model,
                             notes=f"contextualized_topic_models not installed: {exc}")

    log.info("[CTM] contextual=%s, K=%d, epochs=%d",
             contextual_model, n_components, num_epochs)

    # Limit to 5 seeds for CTM — neural training is ~10x more expensive than
    # one BERTopic fit. Reported in notes for transparency.
    ctm_seeds = SEEDS[:5]

    # BoW text for the decoder: lemma+bigram tokenized texts re-joined as
    # whitespace strings (CTM's TopicModelDataPreparation expects strings,
    # then tokenises internally).
    bow_texts = [" ".join(toks) for toks in tokenized_corpus]

    cv_runs, npmi_runs, umass_runs, div_runs = [], [], [], []
    n_topics_runs, fit_time_runs = [], []

    import random as _random  # imported per-loop to limit side-effects

    for seed in ctm_seeds:
        t_run = time.time()
        try:
            # Seed all three RNGs CTM's stack touches: torch (model weights),
            # numpy (qt batching), and stdlib random (dataset shuffling).
            # Missing any one of them leaves CTM partially non-deterministic.
            torch.manual_seed(seed)
            np.random.seed(seed)
            _random.seed(seed)
            qt = TopicModelDataPreparation(contextual_model)
            training_dataset = qt.fit(text_for_contextual=texts,
                                      text_for_bow=bow_texts)
            model = CombinedTM(
                bow_size=len(qt.vocab),
                contextual_size=qt.contextualized_embeddings.shape[1]
                                if hasattr(qt, "contextualized_embeddings") else 384,
                n_components=n_components,
                num_epochs=num_epochs,
            )
            model.fit(training_dataset)
            topics = model.get_topic_lists(TOPN_FOR_COHERENCE)
        except Exception as exc:
            log.warning("  CTM seed=%d failed: %s", seed, exc)
            n_topics_runs.append(0)
            cv_runs.append(float("nan"))
            npmi_runs.append(float("nan"))
            umass_runs.append(float("nan"))
            div_runs.append(float("nan"))
            fit_time_runs.append(time.time() - t_run)
            continue
        coh = compute_coherences(topics, tokenized_corpus, dictionary)
        n_topics_runs.append(len(topics))
        cv_runs.append(coh["c_v"])
        npmi_runs.append(coh["c_npmi"])
        umass_runs.append(coh["u_mass"])
        div_runs.append(topic_diversity(topics))
        fit_time_runs.append(time.time() - t_run)
        log.info("  seed=%d K=%d c_v=%.3f (%.1fs)",
                 seed, len(topics), coh["c_v"], time.time() - t_run)

    agg = _aggregate_seed_runs(cv_runs, npmi_runs, umass_runs, div_runs,
                               n_topics_runs, [], fit_time_runs)
    return VariantResult(
        method="CTM",
        embedding=contextual_model,
        n_topics=agg["n_topics"],
        outlier_pct=0.0,  # CTM assigns all docs probabilistically
        coherence_c_v=agg["coherence_c_v"],
        coherence_c_npmi=agg["coherence_c_npmi"],
        coherence_u_mass=agg["coherence_u_mass"],
        topic_diversity=agg["topic_diversity"],
        fit_seconds=agg["fit_seconds"],
        n_topics_std=agg["n_topics_std"],
        c_v_std=agg["c_v_std"],
        c_v_ci95_low=agg["c_v_ci95_low"],
        c_v_ci95_high=agg["c_v_ci95_high"],
        c_v_median=agg["c_v_median"],
        n_seeds_run=len(ctm_seeds),
        c_v_per_seed=[round(c, 4) for c in cv_runs],
        notes=f"{len(ctm_seeds)} seeds (reduced from {N_SEEDS_FOR_STABILITY} "
              f"due to neural training cost); K={n_components} fixed; "
              f"epochs={num_epochs}; n_valid_for_coherence={agg['n_valid']}",
    )


def eval_classical(
    method: str,
    topic_words_path: Path,
    tokenized_corpus: list[list[str]],
    dictionary,
) -> VariantResult:
    """Read the cached topic_words.json from the existing run and recompute
    extended coherence metrics on it. The model was fit at run time; we just
    score it with the additional metrics here."""
    if not topic_words_path.exists():
        return VariantResult(
            method=method.upper(), embedding=None,
            notes=f"missing {topic_words_path.name}",
        )
    data = json.loads(topic_words_path.read_text())
    top_words = [data[k]["top_words"][:TOPN_FOR_COHERENCE]
                 for k in sorted(data, key=lambda x: int(x))]
    coh = compute_coherences(top_words, tokenized_corpus, dictionary)
    return VariantResult(
        method=method.upper(),
        embedding=None,
        n_topics=len(top_words),
        outlier_pct=0.0,  # classical methods assign all docs
        coherence_c_v=round(coh["c_v"], 4) if not np.isnan(coh["c_v"]) else float("nan"),
        coherence_c_npmi=round(coh["c_npmi"], 4) if not np.isnan(coh["c_npmi"]) else float("nan"),
        coherence_u_mass=round(coh["u_mass"], 4) if not np.isnan(coh["u_mass"]) else float("nan"),
        topic_diversity=round(topic_diversity(top_words), 4),
        fit_seconds=float("nan"),   # fit happened earlier in pipeline
        notes="scored from cached topic_words.json",
    )


def eval_cooccurrence(
    community_summary_path: Path,
    tokenized_corpus: list[list[str]],
    dictionary,
) -> VariantResult:
    """Score the PMI-Louvain community structure as if each community were a
    'topic' (top concepts = top words). Cooccurrence is not a topic model
    proper, so we mark it accordingly in the report."""
    if not community_summary_path.exists():
        return VariantResult(
            method="Cooccurrence", embedding=None,
            notes=f"missing {community_summary_path.name}",
        )
    summary = json.loads(community_summary_path.read_text())
    # Drop singletons — they pollute coherence
    top_words = [c["top_concepts"][:TOPN_FOR_COHERENCE]
                 for c in summary if c["size"] >= 5]
    coh = compute_coherences(top_words, tokenized_corpus, dictionary)
    return VariantResult(
        method="Cooccurrence",
        embedding=None,
        n_topics=len(top_words),
        outlier_pct=float("nan"),
        coherence_c_v=round(coh["c_v"], 4) if not np.isnan(coh["c_v"]) else float("nan"),
        coherence_c_npmi=round(coh["c_npmi"], 4) if not np.isnan(coh["c_npmi"]) else float("nan"),
        coherence_u_mass=round(coh["u_mass"], 4) if not np.isnan(coh["u_mass"]) else float("nan"),
        topic_diversity=round(topic_diversity(top_words), 4),
        fit_seconds=float("nan"),
        notes="reference only — not a topic model strictly; "
              "communities scored as topics for comparability",
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |",
            "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append("nan" if pd.isna(v) else f"{v:.4f}".rstrip("0").rstrip("."))
            else:
                cells.append("" if v is None else str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _paired_wilcoxon_matrix(stochastic_results: list[VariantResult]) -> str:
    """Build a markdown matrix of paired Wilcoxon p-values comparing every
    pair of stochastic variants (BERTopic / Top2Vec / CTM) on per-seed c_v
    scores.

    The seeds are aligned across BERTopic variants (same SEEDS list), so
    per-seed c_v values are *paired* across BERTopic embeddings. Top2Vec
    shares the same SEEDS prefix; CTM uses a shorter prefix (n=5) so its
    column only pairs against the first 5 seeds of the others. Pairs with
    fewer than 3 valid joint observations are reported as `n<3`.
    """
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return "_scipy not installed — paired Wilcoxon table skipped._"

    variants = [r for r in stochastic_results
                if r.c_v_per_seed and any(not np.isnan(v) for v in r.c_v_per_seed)]
    if len(variants) < 2:
        return "_fewer than 2 valid variants — no pairwise comparison possible._"

    # Row/column labels combine method + embedding so BERTopic-specter2
    # is distinguishable from Top2Vec etc.
    names = [f"{r.method}/{r.embedding}" if r.method != "BERTopic" else r.embedding
             for r in variants]
    lines = ["| | " + " | ".join(names) + " |",
             "|" + "|".join("---" for _ in range(len(names) + 1)) + "|"]
    for i, ri in enumerate(variants):
        cells = [names[i]]
        for j, rj in enumerate(variants):
            if i == j:
                cells.append("—")
                continue
            pairs = [(a, b) for a, b in zip(ri.c_v_per_seed, rj.c_v_per_seed)
                     if not (np.isnan(a) or np.isnan(b))]
            if len(pairs) < 3:
                cells.append("n<3")
                continue
            a = np.array([p[0] for p in pairs])
            b = np.array([p[1] for p in pairs])
            if np.allclose(a, b):
                cells.append("=")
                continue
            try:
                stat, p = wilcoxon(a, b, zero_method="wilcox",
                                   alternative="two-sided")
                sig = "***" if p < 0.001 else ("**" if p < 0.01 else
                        ("*" if p < 0.05 else ""))
                cells.append(f"{p:.3f}{sig}")
            except Exception as exc:
                cells.append(f"err:{exc.__class__.__name__}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_reports(results: list[VariantResult], dataset: str, out_dir: Path,
                  file_suffix: str = "",
                  tune_per_embedding: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([asdict(r) for r in results])

    # Order: stochastic neural methods (BERTopic, Top2Vec, CTM) by c_v desc,
    # then classical (LDA/NMF/LSA) + cooc grouped underneath.
    neural = df[df["method"].isin(("BERTopic", "Top2Vec", "CTM"))] \
                .sort_values("coherence_c_v", ascending=False)
    rest = df[~df["method"].isin(("BERTopic", "Top2Vec", "CTM"))] \
                .sort_values("method")
    df = pd.concat([neural, rest], ignore_index=True)
    bt = df[df["method"] == "BERTopic"].sort_values("coherence_c_v", ascending=False)

    sfx = file_suffix
    df.to_csv(out_dir / f"benchmark_methods{sfx}.csv", index=False)
    (out_dir / f"benchmark_methods{sfx}.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2)
    )

    chosen = bt.iloc[0] if len(bt) else None
    # Wilcoxon table: include every stochastic method that recorded per-seed c_v
    stochastic_results = [r for r in results
                          if r.method in ("BERTopic", "Top2Vec", "CTM")
                          and r.c_v_per_seed]

    mode_str = ("**tuned-per-embedding** (each variant grid-searched UMAP × HDBSCAN, "
                "then 30 paired seeds at its own best params)"
                if tune_per_embedding else
                "**shared-config** (every BERTopic variant uses identical "
                "BERTOPIC_FIXED hyperparameters; isolates embedding choice)")
    md = [
        f"# Method × embedding benchmark — {dataset.upper()}",
        "",
        f"**Generated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}`  ",
        f"**Mode:** {mode_str}  ",
        f"**Variants tested:** {len(results)}  ",
        f"**Coherence top-N:** {TOPN_FOR_COHERENCE} words  ",
        f"**BERTopic stability seeds:** {N_SEEDS_FOR_STABILITY} (paired across variants)",
        "",
        "## Metrics used",
        "",
        "- **coherence_c_v** — gensim c_v on top-10 topic words (mean across "
        f"{N_SEEDS_FOR_STABILITY} seeds for BERTopic). Best human-judgement "
        "correlation per Röder, Both & Hinneburg (2015).",
        "- **c_v 95% CI** — t-distribution 95 % confidence interval on the "
        "per-seed mean (BERTopic only).",
        "- **c_v median** — robust to outlier seeds.",
        "- **coherence_c_npmi** / **u_mass** — alternative coherence metrics for sanity.",
        "- **topic_diversity** — Dieng et al. 2020: unique top-10 words "
        "across all topics / total words; 1.0 = no overlap.",
        "- **outlier_pct** — only BERTopic; HDBSCAN's pre-outlier-reduction "
        "unassigned rate.",
        "- **n_topics_std** — spread of topic count across seeds; high = "
        "structurally unstable.",
        "- **fit_seconds** — wall-clock for embed + all seed fits.",
        "",
        "## Headline ranking",
        "",
    ]
    if chosen is not None and not pd.isna(chosen['coherence_c_v']):
        md += [
            f"Best BERTopic variant: **`{chosen['embedding']}`** → "
            f"{int(chosen['n_topics'])} topics (mean), c_v = "
            f"**{chosen['coherence_c_v']:.4f}** "
            f"[95% CI **{chosen['c_v_ci95_low']:.4f}–{chosen['c_v_ci95_high']:.4f}**], "
            f"median {chosen['c_v_median']:.4f}, "
            f"diversity {chosen['topic_diversity']:.4f}, "
            f"outliers {chosen['outlier_pct']:.1f}%, "
            f"std ±{chosen['c_v_std']:.4f} across {N_SEEDS_FOR_STABILITY} seeds.",
            "",
        ]
    md += [
        "## Main table",
        "",
        "Sorted by mean c_v. BERTopic rows on top; classical / cooc below.",
        "",
        _df_to_md(df.drop(columns=["notes", "c_v_per_seed"])),
        "",
        "## Pairwise paired Wilcoxon signed-rank p-values "
        "(BERTopic variants × c_v per seed)",
        "",
        "Paired test on per-seed c_v scores; same UMAP/HDBSCAN random seed "
        "used across all variants so seeds are matched. Stars: "
        "`*` p < 0.05, `**` p < 0.01, `***` p < 0.001. "
        "Empty cell = not significantly different at α = 0.05.",
        "",
        _paired_wilcoxon_matrix(stochastic_results),
        "",
        "## Notes",
        "",
    ]
    for _, r in df.iterrows():
        if r["notes"]:
            md.append(f"- **{r['method']}** ({r['embedding'] or '—'}): {r['notes']}")
    (out_dir / f"benchmark_methods{sfx}.md").write_text("\n".join(md))

    # Plotly scatter — point = mean, error bars = 95 % CI half-width
    try:
        import plotly.graph_objects as go
        bt_only = df[df["method"] == "BERTopic"].dropna(subset=["coherence_c_v"]).copy()
        if len(bt_only):
            err_low = bt_only["coherence_c_v"] - bt_only["c_v_ci95_low"]
            err_high = bt_only["c_v_ci95_high"] - bt_only["coherence_c_v"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=bt_only["embedding"], y=bt_only["coherence_c_v"],
                error_y=dict(type="data", array=err_high, arrayminus=err_low,
                             thickness=1.5, width=8),
                mode="markers+text",
                text=[f"n={n}" for n in bt_only["n_topics"]],
                textposition="top center",
                marker=dict(size=14, color=bt_only["topic_diversity"],
                            colorscale="Viridis", showscale=True,
                            colorbar=dict(title="topic<br>diversity")),
                name="BERTopic",
                hovertemplate=(
                    "%{x}<br>c_v mean: %{y:.3f}<br>"
                    "n_topics: %{text}<br><extra></extra>"
                ),
            ))
            # Classical/cooc as horizontal reference lines (single points)
            for _, r in df[df["method"] != "BERTopic"].iterrows():
                if pd.notna(r["coherence_c_v"]):
                    fig.add_hline(
                        y=r["coherence_c_v"],
                        annotation_text=f"{r['method']} = {r['coherence_c_v']:.3f}",
                        line_dash="dot", line_color="gray",
                        annotation_position="bottom right",
                    )
            fig.update_layout(
                title=f"BERTopic embedding ablation — {dataset.upper()}<br>"
                      f"<sub>Mean c_v ± 95 % CI over "
                      f"{N_SEEDS_FOR_STABILITY} seeds. "
                      "Dotted lines = classical/cooc reference scores.</sub>",
                xaxis_title="Embedding", yaxis_title="Coherence c_v",
                template="plotly_white",
            )
            fig.write_html(str(out_dir / f"benchmark_methods{sfx}.html"))
    except ImportError:
        log.warning("plotly not installed — skipping scatter")

    log.info("Saved benchmark_methods%s.{csv,json,md,html} in %s",
             sfx, out_dir.relative_to(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(dataset: str, tune_per_embedding: bool = False,
         output_suffix: str = "", skip_methods: frozenset[str] = frozenset()) -> None:
    from gensim.corpora import Dictionary

    from litsynth.ingestion.base import ProcessedCorpus

    run_id, settings, _loader = resolve_run_id(dataset)
    BERTOPIC_FIXED.update(_production_bertopic_fixed(settings.paths.model_configs))
    log.info("Dataset: %s, run_id: %s", dataset, run_id)
    global RUN_ID_FOR_CACHE
    RUN_ID_FOR_CACHE = run_id

    processed_dir = PROJECT_ROOT / settings.paths.data_processed
    if not ProcessedCorpus.cache_exists(run_id, processed_dir):
        raise SystemExit(
            f"No cached corpus for {run_id}. "
            f"Run the pipeline first: litsynth run {dataset}"
        )
    corpus = ProcessedCorpus.load(run_id, processed_dir)

    # Same text fed to BERTopic in the real pipeline
    papers_with_text = [p for p in corpus.papers if p.abstract]
    texts = [
        ((p.title + " ") if p.title else "") + p.abstract
        for p in papers_with_text
    ]
    uids = [p.uid for p in papers_with_text]
    tokenized_corpus = [corpus.tokenized_docs[uid] for uid in uids]
    log.info("Benchmark texts: %d, vocab: %d", len(texts), len(corpus.vocab))
    dictionary = Dictionary(tokenized_corpus)

    results: list[VariantResult] = []

    # --- BERTopic variants ---
    for emb_name, emb_id, loader_kind in EMBEDDING_VARIANTS:
        try:
            r = eval_bertopic(
                emb_name, emb_id, loader_kind,
                texts=texts, tokenized_corpus=tokenized_corpus, dictionary=dictionary,
                tune_per_embedding=tune_per_embedding,
            )
            log.info("  → %d topics (mean), c_v=%.3f [95%% CI %.3f–%.3f], "
                     "div=%.3f, outliers=%.1f%%, %.1fs",
                     r.n_topics, r.coherence_c_v, r.c_v_ci95_low,
                     r.c_v_ci95_high, r.topic_diversity, r.outlier_pct,
                     r.fit_seconds)
        except Exception as exc:
            log.warning("  BERTopic %s failed: %s", emb_name, exc)
            r = VariantResult(method="BERTopic", embedding=emb_name,
                              notes=f"failed: {exc}")
        results.append(r)

    # The non-BERTopic methods (Top2Vec, CTM, LDA/NMF/LSA, cooccurrence) are
    # independent of BERTopic's UMAP/HDBSCAN hyperparameters, so their results
    # are identical between the shared-config and tuned-per-embedding runs.
    # When `--tune-per-embedding` is set we skip them and let the reader
    # cross-reference the shared-config report for those rows.
    if not tune_per_embedding:
        log.info("BERTopic fixed configuration (from config/models/<study>/bertopic.yaml): %s", BERTOPIC_FIXED)
        # --- Top2Vec (BERTopic competitor) ---
        if "top2vec" in skip_methods:
            log.info("  Top2Vec skipped (--skip-methods)")
        else:
          try:
            r = eval_top2vec(texts=texts, tokenized_corpus=tokenized_corpus,
                             dictionary=dictionary)
            log.info("  → Top2Vec %d topics (mean), c_v=%.3f, div=%.3f, %.1fs",
                     r.n_topics, r.coherence_c_v, r.topic_diversity, r.fit_seconds)
          except Exception as exc:
            log.warning("  Top2Vec failed: %s", exc)
            r = VariantResult(method="Top2Vec", embedding="all-MiniLM-L6-v2",
                              notes=f"failed: {exc}")
          results.append(r)

        # --- CTM (CombinedTM — neural + BoW hybrid) ---
        if "ctm" in skip_methods:
            log.info("  CTM skipped (--skip-methods)")
        else:
          try:
            r = eval_ctm(texts=texts, tokenized_corpus=tokenized_corpus,
                         dictionary=dictionary)
            log.info("  → CTM %d topics, c_v=%.3f, div=%.3f, %.1fs",
                     r.n_topics, r.coherence_c_v, r.topic_diversity, r.fit_seconds)
          except Exception as exc:
            log.warning("  CTM failed: %s", exc)
            r = VariantResult(method="CTM", embedding="all-MiniLM-L6-v2",
                              notes=f"failed: {exc}")
          results.append(r)

        # --- Classical variants — score the already-fitted models in data/outputs/ ---
        classical_dir = PROJECT_ROOT / "data" / "outputs" / run_id / "classical"
        for method in ("lda", "nmf", "lsa"):
            path = classical_dir / f"{method}_topic_words.json"
            r = eval_classical(method, path, tokenized_corpus, dictionary)
            log.info("  [%s] %d topics, c_v=%.3f, div=%.3f",
                     method.upper(), r.n_topics, r.coherence_c_v, r.topic_diversity)
            results.append(r)

        # --- Cooccurrence reference ---
        cooc_summary = PROJECT_ROOT / "data" / "outputs" / run_id / "cooccurrence" \
                                    / "community_summary.json"
        r = eval_cooccurrence(cooc_summary, tokenized_corpus, dictionary)
        log.info("  [Cooccurrence] %d communities, c_v=%.3f, div=%.3f",
                 r.n_topics, r.coherence_c_v, r.topic_diversity)
        results.append(r)
    else:
        log.info("--tune-per-embedding set: skipping non-BERTopic methods "
                 "(their results are independent of BERTopic hyperparams; "
                 "see shared-config report for those rows).")

    out_dir = PROJECT_ROOT / "data" / "benchmark"
    write_reports(results, dataset, out_dir,
                  file_suffix=output_suffix,
                  tune_per_embedding=tune_per_embedding)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=dataset_choices(), required=True,
    )
    parser.add_argument(
        "--tune-per-embedding", action="store_true",
        help="Grid-search UMAP/HDBSCAN per embedding before the 30-seed "
             "stability run (apples-to-apples 'each method's best foot'). "
             "Default is the shared-config ablation that isolates embedding."
    )
    parser.add_argument(
        "--output-suffix", default="",
        help="Suffix for output filenames. Default empty for the shared-config "
             "run; use --output-suffix=_tuned to keep both side by side."
    )
    parser.add_argument(
        "--skip-methods", default="",
        help="Comma-separated non-BERTopic methods to leave out, e.g. 'top2vec,ctm' "
             "(CTM alone costs over an hour); run them separately later."
    )
    args = parser.parse_args()
    main(args.dataset,
         tune_per_embedding=args.tune_per_embedding,
         output_suffix=args.output_suffix,
         skip_methods=frozenset(m.strip().lower() for m in args.skip_methods.split(",") if m.strip()))
