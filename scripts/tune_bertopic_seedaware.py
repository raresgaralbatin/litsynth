"""Grid-search BERTopic, scoring each configuration over several seeds rather than one.

The earlier tuner (scripts/tune_bertopic.py) evaluates every grid cell at a single seed and
ranks on coherence x diversity x a penalty on extreme topic counts. That is how a cell was
chosen whose topic count ranges from 2 to 14 depending on the seed: a single draw cannot
distinguish a configuration that is good from one that happened to be lucky. This tuner fits
every cell at several seeds and adds the agreement between those fits to the score, so a cell
is preferred only if it returns a similar partition whatever the seed.

Each fit uses the production path: UMAP and HDBSCAN restricted to one thread, the production
keyword vectoriser, and the production outlier reassignment, so the tuned numbers describe the
configuration the pipeline would actually run. Embeddings are computed once, in this process,
and saved next to the report so the grid can be re-checked without re-encoding.

Reported per cell, over the seeds:
    K            median, minimum, maximum, and the number of collapsed fits (K <= 3)
    c_v          mean topic coherence (Röder et al., 2015)
    diversity    mean share of unique words across the topics' top-10 lists (Dieng et al., 2020)
    AMI          mean pairwise agreement between the seeds' assignments — the stability term
    score        c_v x diversity x penalty(median K) x AMI

Outputs to data/tuning/:
    bertopic_seedaware_{run_id}.csv / .md      full grid and the recommendation
    bertopic_seedaware_{run_id}_embeddings.npy the array every cell was fitted on

Usage:
    python scripts/tune_bertopic_seedaware.py --dataset csikszentmihalyi_v4 --seeds 5
"""

from __future__ import annotations

import argparse
import itertools
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
for noisy in ("gensim", "umap", "hdbscan", "sentence_transformers", "transformers",
              "huggingface_hub", "httpx", "BERTopic", "numba"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("tune-seedaware")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts._common import DATASET_PRESETS, resolve_run_id  # noqa: E402

# n_neighbors reaches 50 because that is the cell the previous, single-seed search settled on;
# min_samples is held at the production 5, the least influential of the three.
GRID = {"n_neighbors": [15, 20, 30, 50], "min_cluster_size": [10, 15, 20, 30], "min_samples": [5]}
DEFAULT_SEEDS = [42, 1337, 2024, 7, 13, 100, 314, 271, 1000, 6174]
TOPN = 10
COLLAPSE_K = 3          # a fit with at most this many topics has not segmented the corpus
TARGET_K = (8, 30)      # outside this range the topic count is penalised


def topic_count_penalty(k: float, lo: int = TARGET_K[0], hi: int = TARGET_K[1]) -> float:
    """1 inside the readable range, decaying to 0 outside it."""
    if k <= 0:
        return 0.0
    if lo <= k <= hi:
        return 1.0
    return float(max(0.0, 1.0 - (lo - k) / lo)) if k < lo else float(max(0.0, 1.0 - (k - hi) / hi))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASET_PRESETS), required=True)
    ap.add_argument("--seeds", type=int, default=5, help=f"seeds per cell (max {len(DEFAULT_SEEDS)})")
    ap.add_argument("--model", default="allenai-specter")
    args = ap.parse_args()

    from gensim.corpora import Dictionary
    from sklearn.metrics import adjusted_mutual_info_score as ami
    from src.ingestion.base import ProcessedCorpus
    import bertopic_stability_sweep as sweep     # the production-aligned fit

    seeds = DEFAULT_SEEDS[: args.seeds]
    run_id, settings, _ = resolve_run_id(args.dataset)
    processed = PROJECT_ROOT / settings.paths.data_processed
    if not ProcessedCorpus.cache_exists(run_id, processed):
        raise SystemExit(f"No cached corpus for {run_id}; run the pipeline first.")
    corpus = ProcessedCorpus.load(run_id, processed)
    papers = [p for p in corpus.papers if p.abstract]
    texts = [((p.title + " ") if p.title else "") + p.abstract for p in papers]
    tokenized = [corpus.tokenized_docs[p.uid] for p in papers]
    dictionary = Dictionary(tokenized)
    out_dir = PROJECT_ROOT / "data" / "tuning"
    out_dir.mkdir(parents=True, exist_ok=True)

    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    embeddings = SentenceTransformer(args.model).encode(
        texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True)
    emb_path = out_dir / f"bertopic_seedaware_{run_id}_embeddings.npy"
    np.save(emb_path, embeddings)
    log.info("embedded %d documents in %.0fs → %s", len(texts), time.time() - t0, emb_path.name)

    cells = list(itertools.product(GRID["n_neighbors"], GRID["min_cluster_size"], GRID["min_samples"]))
    log.info("run_id=%s  cells=%d  seeds=%d  fits=%d", run_id, len(cells), len(seeds), len(cells) * len(seeds))

    rows = []
    for i, (nn, mc, ms) in enumerate(cells, start=1):
        t_cell = time.time()
        Ks, cvs, divs, assigns = [], [], [], []
        for seed in seeds:
            topics, words = sweep._fit(embeddings, texts, nn, mc, ms, seed)
            sizes = pd.Series(topics[topics >= 0]).value_counts()
            Ks.append(int(len(sizes)))
            cvs.append(sweep._coherence(words, tokenized, dictionary))
            divs.append(sweep._diversity(words))
            assigns.append(topics)
        pair_ami = [float(ami(a, b)) for a, b in itertools.combinations(assigns, 2)]
        k_med = float(np.median(Ks))
        cv, dv = float(np.nanmean(cvs)), float(np.nanmean(divs))
        stability = float(np.mean(pair_ami)) if pair_ami else 1.0
        score = cv * dv * topic_count_penalty(k_med) * max(0.0, stability)
        rows.append({"n_neighbors": nn, "min_cluster_size": mc, "min_samples": ms,
                     "K_median": k_med, "K_min": min(Ks), "K_max": max(Ks),
                     "n_collapsed": int(sum(1 for k in Ks if k <= COLLAPSE_K)), "n_seeds": len(seeds),
                     "c_v": round(cv, 4), "diversity": round(dv, 4),
                     "ami_pairwise_mean": round(stability, 4),
                     "ami_pairwise_min": round(float(np.min(pair_ami)), 4) if pair_ami else 1.0,
                     "score": round(score, 4), "seconds": round(time.time() - t_cell, 1)})
        r = rows[-1]
        log.info("[%2d/%d] nn=%-2d mc=%-2d → K %d (%d–%d) collapsed=%d c_v=%.3f div=%.3f AMI=%.3f score=%.4f (%.0fs)",
                 i, len(cells), nn, mc, r["K_median"], r["K_min"], r["K_max"], r["n_collapsed"],
                 r["c_v"], r["diversity"], r["ami_pairwise_mean"], r["score"], r["seconds"])

    df = pd.DataFrame(rows).sort_values("score", ascending=False)
    df.to_csv(out_dir / f"bertopic_seedaware_{run_id}.csv", index=False)
    usable = df[df["n_collapsed"] == 0]
    best = (usable if len(usable) else df).iloc[0]

    cols = ["n_neighbors", "min_cluster_size", "min_samples", "K_median", "K_min", "K_max",
            "n_collapsed", "c_v", "diversity", "ami_pairwise_mean", "ami_pairwise_min", "score"]
    def table(d: pd.DataFrame) -> str:
        out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in d.iterrows()]
        return "\n".join(out)

    L = [f"# BERTopic grid search, scored over {len(seeds)} seeds — {args.dataset} (`{run_id}`)", "",
         f"{len(texts)} documents, embedding model `{args.model}`, {len(cells)} configurations x "
         f"{len(seeds)} seeds. Every fit uses the production path (single-threaded UMAP and HDBSCAN, "
         f"production keyword vectoriser, outlier reassignment). Embeddings: `{emb_path.name}`.", "",
         "## Score", "",
         "`score = c_v x diversity x penalty(median K) x mean pairwise AMI`", "",
         f"- **c_v** — mean topic coherence over the seeds (Röder et al., 2015).",
         f"- **diversity** — mean share of unique words across the topics' top-{TOPN} lists.",
         f"- **penalty(K)** — 1 for a median topic count in {TARGET_K[0]}–{TARGET_K[1]}, decaying outside it.",
         f"- **mean pairwise AMI** — agreement between the seeds' document assignments. This term is "
         f"what the earlier single-seed search could not measure.",
         f"- **collapsed** — fits returning at most {COLLAPSE_K} topics, i.e. no segmentation. A cell with "
         f"any collapsed fit is not recommended even if its score is high.", "",
         "## Recommendation", "",
         "```yaml",
         f"umap:\n  n_neighbors: {int(best['n_neighbors'])}",
         f"hdbscan:\n  min_cluster_size: {int(best['min_cluster_size'])}\n  min_samples: {int(best['min_samples'])}",
         "```", "",
         f"→ median {int(best['K_median'])} topics (range {int(best['K_min'])}–{int(best['K_max'])} over "
         f"{len(seeds)} seeds), coherence {best['c_v']:.3f}, diversity {best['diversity']:.3f}, "
         f"pairwise AMI {best['ami_pairwise_mean']:.3f}, no collapsed fit.", "",
         f"## Cells without a collapsed fit ({len(usable)} of {len(df)})", "", table(usable.head(10)), "",
         "## Full grid, by score", "", table(df), ""]
    (out_dir / f"bertopic_seedaware_{run_id}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:24]))
    print(f"\nwrote data/tuning/bertopic_seedaware_{run_id}.{{csv,md}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
