"""Fit NMF on a corpus tokenised with `gensim.utils.simple_preprocess`
instead of the project's standard spaCy + bigram pipeline. Output goes to
`data/outputs/{run_id}/classical_nmf_gensim/` so it sits next to (not
on top of) the production `classical/` artefacts.

Why this variant exists:

  - The tokenizer benchmark established `gensim_simple` as the c_v winner
    for both LDA and NMF on this corpus. The supervisor asked for the
    `gensim_simple` + NMF combination as a head-to-head reference next to
    BERTopic so we can attribute the c_v gap purely to model choice (not
    tokenizer). NMF is included because c_v on the curated corpus already
    showed NMF ≈ MiniLM (0.566 vs 0.592) — close enough that a different
    tokenizer might swap their order.

NMF specifics:

  - `init="nndsvd"` (Non-negative Double SVD) gives a *deterministic*
    initialisation, so no seed bootstrap is needed for stability — the fit
    is reproducible bit-for-bit. We pick n_topics by grid search on c_v.

Usage:
    python scripts/run_nmf_gensim_simple.py --dataset csikszentmihalyi
    python scripts/run_nmf_gensim_simple.py --dataset csikszentmihalyi \\
        --n-topics 8   # skip grid search, fit at fixed K
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
for noisy in ("gensim", "sklearn"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("nmf_gs")

from scripts._common import (  # noqa: E402
    DATASET_PRESETS, PROJECT_ROOT, resolve_run_id,
)


def _tokenize_simple(texts: list[str]) -> list[list[str]]:
    """Apply gensim's `simple_preprocess` (lowercase, deaccent, drop tokens
    with len ∉ [2, 15]). Crucially: NO stemming, NO lemmatisation, NO
    bigrams — that minimalism is what gave it the highest c_v in the
    tokenizer ablation."""
    from gensim.utils import simple_preprocess
    return [simple_preprocess(t, deacc=True, min_len=2, max_len=15) for t in texts]


def _coherence_grid(
    tokenized: list[list[str]],
    matrix,
    feature_names: np.ndarray,
    dictionary,
    n_topics_range: list[int],
    seed: int,
) -> dict[int, dict]:
    """Grid-search NMF n_topics on c_v. Returns map K → {c_v, top_words}."""
    from gensim.models.coherencemodel import CoherenceModel
    from sklearn.decomposition import NMF

    results = {}
    for K in n_topics_range:
        t0 = time.time()
        model = NMF(n_components=K, init="nndsvd", solver="cd",
                    l1_ratio=0.0, max_iter=500, tol=1e-4, random_state=seed)
        model.fit(matrix)
        H = model.components_
        top_words = [[feature_names[i] for i in np.argsort(row)[-10:][::-1]]
                     for row in H]
        # Filter to dictionary vocab (sklearn-tokenised words must overlap
        # gensim_simple dictionary, which they will since we built the dict
        # from the same tokeniser — but safe-guard anyway)
        filtered = [[w for w in tp if w in dictionary.token2id] for tp in top_words]
        filtered = [tp for tp in filtered if len(tp) >= 2]
        try:
            cm = CoherenceModel(topics=filtered, texts=tokenized,
                                dictionary=dictionary, coherence="c_v",
                                topn=10, processes=1)
            cv = float(cm.get_coherence())
        except Exception as exc:
            log.warning("  K=%d coherence failed: %s", K, exc)
            cv = float("nan")
        results[K] = {"c_v": cv, "top_words": top_words, "model": model,
                      "elapsed_s": round(time.time() - t0, 1)}
        log.info("K=%2d → c_v=%.4f (%.1fs)", K, cv, time.time() - t0)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASET_PRESETS), required=True)
    parser.add_argument("--n-topics", type=int, default=None,
                        help="If given, skip grid search and fit at this K")
    parser.add_argument("--k-min", type=int, default=5)
    parser.add_argument("--k-max", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from src.ingestion.base import ProcessedCorpus
    from gensim.corpora import Dictionary
    from sklearn.feature_extraction.text import TfidfVectorizer

    run_id, settings, _loader = resolve_run_id(args.dataset)
    log.info("Dataset: %s, run_id: %s", args.dataset, run_id)

    processed_dir = PROJECT_ROOT / settings.paths.data_processed
    if not ProcessedCorpus.cache_exists(run_id, processed_dir):
        raise SystemExit(
            f"No cached corpus for {run_id}. "
            f"Run scripts/run_pipeline.py --dataset {args.dataset} first."
        )
    corpus = ProcessedCorpus.load(run_id, processed_dir)
    papers_with_text = [p for p in corpus.papers if p.abstract]
    texts_raw = [((p.title + " ") if p.title else "") + p.abstract
                 for p in papers_with_text]
    uids = [p.uid for p in papers_with_text]
    titles = [p.title for p in papers_with_text]
    authors = [p.authors for p in papers_with_text]
    years = [p.year for p in papers_with_text]
    log.info("Loaded %d papers with abstracts", len(texts_raw))

    # 1) Re-tokenise with gensim simple_preprocess
    tokenized = _tokenize_simple(texts_raw)
    n_tokens = sum(len(d) for d in tokenized)
    log.info("Gensim simple tokeniser: %d tokens, avg %.1f tokens/doc",
             n_tokens, n_tokens / len(tokenized))

    # 2) Build TF-IDF over the simple-tokenised text. We feed sklearn
    # pre-tokenised, whitespace-joined strings so it doesn't re-tokenise.
    joined = [" ".join(toks) for toks in tokenized]
    vectorizer = TfidfVectorizer(tokenizer=str.split, lowercase=False,
                                 min_df=5, max_df=0.95,
                                 token_pattern=None)
    matrix = vectorizer.fit_transform(joined)
    feature_names = np.array(vectorizer.get_feature_names_out())
    log.info("TF-IDF matrix: %d × %d (min_df=5)", matrix.shape[0], matrix.shape[1])

    dictionary = Dictionary(tokenized)

    # 3) Grid-search K (or use --n-topics)
    out_dir = PROJECT_ROOT / "data" / "outputs" / run_id / "classical_nmf_gensim"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.n_topics is not None:
        n_topics_range = [args.n_topics]
    else:
        n_topics_range = list(range(args.k_min, args.k_max + 1))
    log.info("Grid: K ∈ %s", n_topics_range)
    grid = _coherence_grid(tokenized, matrix, feature_names, dictionary,
                           n_topics_range, args.seed)

    # 4) Pick best K by c_v
    best_K = max(grid, key=lambda k: -np.inf if np.isnan(grid[k]["c_v"])
                                              else grid[k]["c_v"])
    best = grid[best_K]
    log.info("Best K = %d (c_v = %.4f)", best_K, best["c_v"])

    # Drop the non-best fitted NMF models so peak memory stays at one model
    # rather than `len(n_topics_range)` × model footprint (matters on larger
    # corpora like Wilden 4,796 docs).
    for K, rec in grid.items():
        if K != best_K:
            rec.pop("model", None)

    # Use `transform` (not `fit_transform`) so we project documents through
    # the already-fitted model — fit_transform would re-run the factorisation
    # and silently change H, decoupling the document-topic matrix from the
    # top-word table written to nmf_topic_words.json.
    final = best["model"]
    H = final.components_
    W = final.transform(matrix)
    W_norm = W / (W.sum(axis=1, keepdims=True) + 1e-10)

    # 5) Save artefacts mirroring the standard classical/ layout
    # topic_words.json:  { "0": { "top_words": [...] }, ... }
    topic_words_json = {str(t): {"top_words": best["top_words"][t]}
                        for t in range(best_K)}
    (out_dir / "nmf_topic_words.json").write_text(
        json.dumps(topic_words_json, indent=2, ensure_ascii=False))

    # doc-topics CSV (per paper, top topic + prob)
    top_topic = W_norm.argmax(axis=1)
    top_prob  = W_norm.max(axis=1)
    papers_df = pd.DataFrame({
        "uid": uids, "title": titles,
        "authors": ["; ".join(a) if a else "" for a in authors],
        "year": years, "topic_id": top_topic.astype(int),
        "topic_prob": top_prob,
    }).sort_values(["topic_id", "year"], ascending=[True, False])
    papers_df.to_csv(out_dir / "papers.csv", index=False)
    papers_df.to_parquet(out_dir / "doc_topics.parquet", index=False)

    # topic_info CSV
    topic_info = pd.DataFrame([
        {"Topic": t, "Count": int((top_topic == t).sum()),
         "Top_Words": ", ".join(best["top_words"][t][:8])}
        for t in range(best_K)
    ])
    topic_info.to_csv(out_dir / "topic_info.csv", index=False)

    # full grid + summary
    grid_summary = {str(K): {"c_v": grid[K]["c_v"],
                             "elapsed_s": grid[K]["elapsed_s"]}
                    for K in grid}
    summary = {
        "tokenizer": "gensim_simple_preprocess",
        "vectorizer": "sklearn_tfidf(min_df=5, max_df=0.95)",
        "method": "NMF (nndsvd init, deterministic)",
        "best_K": best_K,
        "best_c_v": best["c_v"],
        "vocab_size": int(matrix.shape[1]),
        "n_docs": int(matrix.shape[0]),
        "grid": grid_summary,
        "seed": args.seed,
    }
    (out_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, default=float))

    log.info("Saved → %s (K=%d, c_v=%.4f)",
             out_dir.relative_to(PROJECT_ROOT), best_K, best["c_v"])


if __name__ == "__main__":
    main()
