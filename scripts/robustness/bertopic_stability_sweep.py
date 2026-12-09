"""BERTopic seed-stability sweep — the evidence behind the "stable region" claim.

Fits the production BERTopic configuration (same embeddings, same UMAP /
HDBSCAN settings, same keyword vectoriser, same outlier reduction) at several
random seeds for each cell of a small (n_neighbors × min_cluster_size) grid,
and records what moves.

Why this exists: a single run at a single seed says nothing about whether
the topic count K is a property of the corpus or of the seed. Earlier
in-session sweeps found K ranging 12–24 across seeds at the tuned setting
(n_neighbors=20) and narrowing to 12–14 at n_neighbors=50, but those results
were never written to disk. This script makes the sweep a reproducible
artefact under data/outputs/{run_id}/bertopic_stability/.

Reported per grid cell:
  - K per seed; min / max / mean / sd
  - outliers per seed
  - largest-topic share per seed (is the "mega-topic" seed-dependent?)
  - c_v coherence and topic diversity per seed
  - pairwise Adjusted Mutual Information between every pair of seeds
    (mean and min) — the partition-level stability measure
  - AMI of every seed against the first seed (the production seed, 42)

Outputs (never touches bertopic/ or any variant folder):
  bertopic_stability/sweep_runs.csv       one row per (cell, seed)
  bertopic_stability/sweep_summary.csv    one row per cell
  bertopic_stability/pairwise_ami.csv     every seed pair, per cell
  bertopic_stability/assignments.parquet  uid × "nn{nn}_mc{mc}_s{seed}" → topic_id
  bertopic_stability/summary.md           human-readable version of the above

Usage:
    python scripts/robustness/bertopic_stability_sweep.py --dataset csikszentmihalyi_v3
    python scripts/robustness/bertopic_stability_sweep.py --dataset csikszentmihalyi_v3 \\
        --grid 20:20,50:20,50:10 --seeds 10

Embeddings: the production SPECTER cache (data/processed/embeddings_specter.npy)
is reused when its metadata matches this corpus (same n_docs and same
uid-prefix hash as src/litsynth/text_mining/bertopic_model.py computes); otherwise
they are recomputed with sentence-transformers and stored under the sweep
folder, leaving the production cache untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from litsynth.datasets import dataset_choices, resolve_run_id
from litsynth.experiments import load_experiment_settings
from litsynth.paths import PROJECT_ROOT

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
for noisy in ("gensim", "umap", "hdbscan", "sentence_transformers",
              "transformers", "huggingface_hub", "httpx", "BERTopic", "numba"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("stability")


# Same first ten seeds as scripts/benchmarks/benchmark_tokenizers.py::SEEDS, so every
# seed-based figure in the report draws on one seed list. 42 first: it is the
# production seed, so "AMI vs seed 42" reads as "AMI vs the reported run".
DEFAULT_SEEDS = list(load_experiment_settings().seeds)  # config/experiments.yaml
DEFAULT_GRID = "20:20,50:20,50:10"   # n_neighbors:min_cluster_size
TOPN = 10                            # words per topic for c_v and diversity


# ---------------------------------------------------------------------------
# Corpus and embeddings
# ---------------------------------------------------------------------------

def _load_corpus(dataset: str):
    """Load the cached ProcessedCorpus for a dataset preset. Fails if absent."""
    from litsynth.ingestion.base import ProcessedCorpus
    run_id, settings, _ = resolve_run_id(dataset)
    processed_dir = PROJECT_ROOT / settings.paths.data_processed
    if not ProcessedCorpus.cache_exists(run_id, processed_dir):
        raise SystemExit(f"No cached corpus for {run_id}. "
                         f"Run `litsynth run` --dataset {dataset} first.")
    corpus = ProcessedCorpus.load(run_id, processed_dir)
    papers = [p for p in corpus.papers if p.abstract]
    texts = [((p.title + " ") if p.title else "") + p.abstract for p in papers]
    uids = [p.uid for p in papers]
    tokenized = [corpus.tokenized_docs[u] for u in uids]
    return run_id, settings, texts, uids, tokenized


def _embeddings(settings, texts: list[str], uids: list[str],
                model_name: str, out_dir: Path) -> np.ndarray:
    """Reuse the production embedding cache when it matches; else recompute."""
    cache = PROJECT_ROOT / "data" / "processed" / "embeddings_specter.npy"
    meta = cache.with_suffix(".meta.json")
    uid_hash = hashlib.sha256("|".join(uids[:10]).encode()).hexdigest()[:12]
    if cache.exists() and meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        if (m.get("n_docs") == len(texts) and m.get("uid_hash") == uid_hash
                and m.get("model_name") == model_name):
            log.info("Using production embedding cache %s (%s, %d docs)",
                     cache.name, model_name, len(texts))
            return np.load(cache)
    log.info("Production cache does not match this corpus — embedding with %s", model_name)
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(model_name)
    emb = enc.encode(texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True)
    np.save(out_dir / "embeddings.npy", emb)
    (out_dir / "embeddings.meta.json").write_text(json.dumps(
        {"n_docs": len(texts), "uid_hash": uid_hash, "model_name": model_name}, indent=2))
    return emb


# ---------------------------------------------------------------------------
# One fit, production-equivalent
# ---------------------------------------------------------------------------

def _vectorizer():
    """The production keyword vectoriser (src/litsynth/text_mining/bertopic_model.py)."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
    stops = set(ENGLISH_STOP_WORDS)
    sw = PROJECT_ROOT / "src" / "preprocessing" / "stopwords.txt"
    if sw.exists():
        stops.update(w for line in sw.read_text(encoding="utf-8").splitlines()
                     if (w := line.strip()) and not w.startswith("#"))
    return CountVectorizer(ngram_range=(1, 3), stop_words=list(stops), min_df=2)


def _fit(embeddings: np.ndarray, texts: list[str], nn: int, mc: int, ms: int,
         seed: int) -> tuple[np.ndarray, list[list[str]]]:
    """Fit BERTopic once. Returns (assignments, top words per topic)."""
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP
    umap = UMAP(n_neighbors=nn, n_components=5, min_dist=0.0, metric="cosine",
                random_state=seed, n_jobs=1, verbose=False)
    hdb = HDBSCAN(min_cluster_size=mc, min_samples=ms, cluster_selection_method="eom",
                  prediction_data=True, core_dist_n_jobs=1)
    vec = _vectorizer()
    model = BERTopic(umap_model=umap, hdbscan_model=hdb, vectorizer_model=vec,
                     top_n_words=TOPN, calculate_probabilities=False, verbose=False)
    topics, _ = model.fit_transform(texts, embeddings=embeddings)
    try:
        topics = model.reduce_outliers(texts, topics, strategy="distributions", threshold=0.1)
        # Pass the vectoriser explicitly: update_topics(None) silently swaps in a
        # bare CountVectorizer and the top words degrade to function words.
        model.update_topics(texts, topics=topics, vectorizer_model=model.vectorizer_model)
    except Exception as exc:  # noqa: BLE001 — degrade to the unreduced partition, loudly
        log.warning("reduce_outliers failed (seed=%d): %s", seed, exc)
    words = [[w for w, _ in model.get_topic(t)[:TOPN]]
             for t in sorted(set(topics)) if t != -1]
    return np.asarray(topics, dtype=int), words


def _coherence(words: list[list[str]], tokenized, dictionary) -> float:
    from gensim.models.coherencemodel import CoherenceModel
    words = [[w for w in tp if w in dictionary.token2id] for tp in words]
    words = [tp for tp in words if len(tp) >= 2]
    if not words:
        return float("nan")
    cm = CoherenceModel(topics=words, texts=tokenized, dictionary=dictionary,
                        coherence="c_v", topn=TOPN, processes=1)
    return float(cm.get_coherence())


def _diversity(words: list[list[str]]) -> float:
    flat = [w for tp in words for w in tp[:TOPN]]
    return len(set(flat)) / max(len(flat), 1)


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

def _parse_grid(spec: str) -> list[tuple[int, int]]:
    cells = []
    for item in spec.split(","):
        nn, mc = item.strip().split(":")
        cells.append((int(nn), int(mc)))
    return cells


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=dataset_choices(), required=True)
    ap.add_argument("--grid", default=DEFAULT_GRID,
                    help="comma-separated n_neighbors:min_cluster_size cells")
    ap.add_argument("--seeds", type=int, default=len(DEFAULT_SEEDS),
                    help=f"how many of the fixed seed list to use (max {len(DEFAULT_SEEDS)})")
    ap.add_argument("--min-samples", type=int, default=5)
    ap.add_argument("--embedding", default="allenai-specter")
    args = ap.parse_args()

    from gensim.corpora import Dictionary
    from sklearn.metrics import adjusted_mutual_info_score as ami

    seeds = DEFAULT_SEEDS[: args.seeds]
    cells = _parse_grid(args.grid)
    run_id, settings, texts, uids, tokenized = _load_corpus(args.dataset)
    out_dir = PROJECT_ROOT / "data" / "outputs" / run_id / "bertopic_stability"
    out_dir.mkdir(parents=True, exist_ok=True)
    dictionary = Dictionary(tokenized)
    log.info("run_id=%s  docs=%d  cells=%s  seeds=%s", run_id, len(texts), cells, seeds)

    embeddings = _embeddings(settings, texts, uids, args.embedding, out_dir)

    runs: list[dict] = []
    assignments: dict[str, np.ndarray] = {}
    for (nn, mc), seed in itertools.product(cells, seeds):
        t0 = time.time()
        topics, words = _fit(embeddings, texts, nn, mc, args.min_samples, seed)
        key = f"nn{nn}_mc{mc}_s{seed}"
        assignments[key] = topics
        sizes = pd.Series(topics[topics >= 0]).value_counts()
        runs.append({
            "n_neighbors": nn, "min_cluster_size": mc, "min_samples": args.min_samples,
            "seed": seed, "K": int(len(sizes)), "outliers": int((topics == -1).sum()),
            "largest_topic": int(sizes.iloc[0]) if len(sizes) else 0,
            "largest_share": float(sizes.iloc[0] / len(topics)) if len(sizes) else 0.0,
            "c_v": _coherence(words, tokenized, dictionary), "diversity": _diversity(words),
            "seconds": round(time.time() - t0, 1),
        })
        r = runs[-1]
        log.info("nn=%d mc=%d seed=%-5d → K=%2d outliers=%3d largest=%.1f%% c_v=%.3f (%.0fs)",
                 nn, mc, seed, r["K"], r["outliers"], 100 * r["largest_share"], r["c_v"], r["seconds"])

    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(out_dir / "sweep_runs.csv", index=False)
    pd.DataFrame({"uid": uids, **assignments}).to_parquet(out_dir / "assignments.parquet", index=False)

    # Pairwise AMI within each cell
    pairs, summary = [], []
    for nn, mc in cells:
        keys = [f"nn{nn}_mc{mc}_s{s}" for s in seeds]
        vals = []
        for a, b in itertools.combinations(keys, 2):
            v = float(ami(assignments[a], assignments[b]))
            vals.append(v)
            pairs.append({"n_neighbors": nn, "min_cluster_size": mc, "a": a, "b": b, "ami": v})
        vs_first = [float(ami(assignments[keys[0]], assignments[k])) for k in keys[1:]]
        sub = runs_df[(runs_df.n_neighbors == nn) & (runs_df.min_cluster_size == mc)]
        summary.append({
            "n_neighbors": nn, "min_cluster_size": mc, "seeds": len(seeds),
            "K_min": int(sub.K.min()), "K_max": int(sub.K.max()),
            "K_mean": round(float(sub.K.mean()), 1), "K_sd": round(float(sub.K.std(ddof=0)), 2),
            "outliers_mean": round(float(sub.outliers.mean()), 1),
            "largest_share_min": round(float(sub.largest_share.min()), 3),
            "largest_share_max": round(float(sub.largest_share.max()), 3),
            "c_v_mean": round(float(sub.c_v.mean()), 3), "c_v_sd": round(float(sub.c_v.std(ddof=0)), 3),
            "diversity_mean": round(float(sub.diversity.mean()), 3),
            "ami_pairwise_mean": round(float(np.mean(vals)), 3),
            "ami_pairwise_min": round(float(np.min(vals)), 3),
            "ami_vs_seed42_mean": round(float(np.mean(vs_first)), 3),
            "ami_vs_seed42_min": round(float(np.min(vs_first)), 3),
        })
    pd.DataFrame(pairs).to_csv(out_dir / "pairwise_ami.csv", index=False)
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out_dir / "sweep_summary.csv", index=False)

    lines = [f"# BERTopic seed-stability sweep — run `{run_id}`", "",
             f"Corpus: {len(texts)} documents · embedding: {args.embedding} · "
             f"seeds: {seeds} · min_samples={args.min_samples}", "",
             "Every fit uses the production pipeline's UMAP, HDBSCAN, keyword vectoriser and",
             "outlier reduction. Only the seed and the two grid parameters vary.", "",
             "## Per cell", "",
             "| nn | mc | K range | K mean ± sd | outliers | largest topic share | c_v | AMI pairwise (mean / min) | AMI vs seed 42 (mean / min) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['n_neighbors']} | {s['min_cluster_size']} | {s['K_min']}–{s['K_max']} | "
                     f"{s['K_mean']} ± {s['K_sd']} | {s['outliers_mean']} | "
                     f"{100*s['largest_share_min']:.0f}–{100*s['largest_share_max']:.0f}% | "
                     f"{s['c_v_mean']:.3f} ± {s['c_v_sd']:.3f} | "
                     f"{s['ami_pairwise_mean']:.2f} / {s['ami_pairwise_min']:.2f} | "
                     f"{s['ami_vs_seed42_mean']:.2f} / {s['ami_vs_seed42_min']:.2f} |")
    lines += ["", "## Per fit", "", "| nn | mc | seed | K | outliers | largest topic | share | c_v | diversity |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        lines.append(f"| {r['n_neighbors']} | {r['min_cluster_size']} | {r['seed']} | {r['K']} | "
                     f"{r['outliers']} | {r['largest_topic']} | {100*r['largest_share']:.1f}% | "
                     f"{r['c_v']:.3f} | {r['diversity']:.3f} |")
    lines += ["", "## Reading it", "",
              "- A cell is *stable* when K varies by at most a few topics across seeds and",
              "  pairwise AMI is high (≳ 0.8). Report that cell's configuration.",
              "- If the largest-topic share is similar in every fit of every cell, the",
              "  large topic is corpus structure, not a seed or parameter artefact.",
              "- c_v is computed on the same tokenised corpus for every fit, so values are",
              "  comparable across cells here (unlike across tokenisers).", ""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(summary_df.to_string(index=False))
    print(f"\nwrote {out_dir.relative_to(PROJECT_ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
