"""Is BERTopic reproducible from the raw text, or only from a fixed embedding array?

The seed sweep (scripts/bertopic_stability_sweep.py) varies the clustering seed while holding
one embedding array fixed. That answers "does the seed decide the result?" but not "does the
result come back if we run the whole thing again?", because the embedding step is repeated in
a new process every time the pipeline runs.

This script separates the two sources of variation. It computes the document embeddings E
times, each in its own subprocess so that each is an independent encoder session, and then
fits BERTopic at S clustering seeds on each array. The result is an E x S grid of topic
counts per grid cell, which separates:

  within an embedding array   — the seed effect the sweep measures
  across embedding arrays     — the session effect, which the sweep cannot see

The encoder is exactly deterministic inside one process, so the arrays differ only by
float32-level rounding; whether that is enough to change the clustering is the question.

Outputs, under data/outputs/{run_id}/bertopic_embedding_stability/:
  embeddings_{e}.npy      the E embedding arrays, kept so every number here can be re-checked
  runs.csv                one row per (cell, embedding array, seed)
  summary.csv             one row per (cell, embedding array) and per cell
  summary.md              human-readable version, with the pairwise array differences

Usage:
    python scripts/bertopic_embedding_stability.py --dataset csikszentmihalyi_v4 \
        --grid "50:20,20:20" --embeddings 3 --seeds 10
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import subprocess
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
log = logging.getLogger("embed-stability")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts._common import DATASET_PRESETS, resolve_run_id  # noqa: E402

DEFAULT_SEEDS = [42, 1337, 2024, 7, 13, 100, 314, 271, 1000, 6174]

# Encoding is done in a subprocess so that every array is an independent encoder session:
# inside one process the encoder returns bit-identical vectors, which would hide the effect
# this script exists to measure.
_EMBED_SHIM = """
import json, sys
import numpy as np
from sentence_transformers import SentenceTransformer
texts = json.loads(sys.stdin.read())
enc = SentenceTransformer(sys.argv[1])
emb = enc.encode(texts, batch_size=int(sys.argv[2]), show_progress_bar=False, convert_to_numpy=True)
np.save(sys.argv[3], emb)
"""


def embed_in_subprocess(texts: list[str], model_name: str, batch_size: int, out: Path) -> np.ndarray:
    """One independent encoder session; returns the array it wrote."""
    proc = subprocess.run([sys.executable, "-c", _EMBED_SHIM, model_name, str(batch_size), str(out)],
                          input=json.dumps(texts), text=True, capture_output=True, cwd=PROJECT_ROOT)
    if proc.returncode != 0:
        raise SystemExit(f"embedding subprocess failed:\n{proc.stderr[-2000:]}")
    return np.load(out)


def load_corpus(dataset: str):
    from src.ingestion.base import ProcessedCorpus
    run_id, settings, _ = resolve_run_id(dataset)
    processed = PROJECT_ROOT / settings.paths.data_processed
    if not ProcessedCorpus.cache_exists(run_id, processed):
        raise SystemExit(f"No cached corpus for {run_id}; run the pipeline first.")
    corpus = ProcessedCorpus.load(run_id, processed)
    papers = [p for p in corpus.papers if p.abstract]
    texts = [((p.title + " ") if p.title else "") + p.abstract for p in papers]
    uids = [p.uid for p in papers]
    tokenized = [corpus.tokenized_docs[u] for u in uids]
    return run_id, settings, texts, uids, tokenized


def parse_grid(spec: str) -> list[tuple[int, int]]:
    return [(int(nn), int(mc)) for nn, mc in (c.split(":") for c in spec.split(","))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASET_PRESETS), required=True)
    ap.add_argument("--grid", default="50:20,20:20", help="comma-separated n_neighbors:min_cluster_size")
    ap.add_argument("--embeddings", type=int, default=3, help="independent encoder sessions")
    ap.add_argument("--seeds", type=int, default=len(DEFAULT_SEEDS))
    ap.add_argument("--min-samples", type=int, default=5)
    ap.add_argument("--model", default="allenai-specter")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    from gensim.corpora import Dictionary
    from sklearn.metrics import adjusted_mutual_info_score as ami
    import bertopic_stability_sweep as sweep   # reuse the production-aligned fit

    seeds = DEFAULT_SEEDS[: args.seeds]
    cells = parse_grid(args.grid)
    run_id, settings, texts, uids, tokenized = load_corpus(args.dataset)
    out_dir = PROJECT_ROOT / "data" / "outputs" / run_id / "bertopic_embedding_stability"
    out_dir.mkdir(parents=True, exist_ok=True)
    dictionary = Dictionary(tokenized)
    log.info("run_id=%s docs=%d cells=%s embeddings=%d seeds=%d",
             run_id, len(texts), cells, args.embeddings, len(seeds))

    arrays = []
    for e in range(args.embeddings):
        path = out_dir / f"embeddings_{e}.npy"
        t0 = time.time()
        arr = embed_in_subprocess(texts, args.model, args.batch_size, path)
        arrays.append(arr)
        log.info("embedding session %d/%d in %.0fs → %s", e + 1, args.embeddings, time.time() - t0, path.name)
    diffs = [(i, j, float(np.abs(arrays[i] - arrays[j]).max()))
             for i, j in itertools.combinations(range(len(arrays)), 2)]
    for i, j, d in diffs:
        log.info("  max |difference| between session %d and %d: %.3g", i, j, d)

    rows, assignments = [], {}
    for (nn, mc), e, seed in itertools.product(cells, range(len(arrays)), seeds):
        t0 = time.time()
        topics, words = sweep._fit(arrays[e], texts, nn, mc, args.min_samples, seed)
        key = f"nn{nn}_mc{mc}_e{e}_s{seed}"
        assignments[key] = topics
        sizes = pd.Series(topics[topics >= 0]).value_counts()
        rows.append({"n_neighbors": nn, "min_cluster_size": mc, "embedding": e, "seed": seed,
                     "K": int(len(sizes)), "outliers": int((topics == -1).sum()),
                     "largest_share": float(sizes.iloc[0] / len(topics)) if len(sizes) else 0.0,
                     "c_v": sweep._coherence(words, tokenized, dictionary), "seconds": round(time.time() - t0, 1)})
        r = rows[-1]
        log.info("nn=%d mc=%d emb=%d seed=%-5d → K=%2d largest=%.1f%% c_v=%.3f (%.0fs)",
                 nn, mc, e, seed, r["K"], 100 * r["largest_share"], r["c_v"], r["seconds"])
    runs = pd.DataFrame(rows)
    runs.to_csv(out_dir / "runs.csv", index=False)

    # Agreement within one embedding array (seed effect) and across arrays at equal seed
    # (session effect) — the two questions the grid separates.
    summary = []
    for nn, mc in cells:
        sub = runs[(runs.n_neighbors == nn) & (runs.min_cluster_size == mc)]
        within = []
        for e in range(len(arrays)):
            keys = [f"nn{nn}_mc{mc}_e{e}_s{s}" for s in seeds]
            within += [float(ami(assignments[a], assignments[b])) for a, b in itertools.combinations(keys, 2)]
        across = []
        for s in seeds:
            keys = [f"nn{nn}_mc{mc}_e{e}_s{s}" for e in range(len(arrays))]
            across += [float(ami(assignments[a], assignments[b])) for a, b in itertools.combinations(keys, 2)]
        summary.append({
            "n_neighbors": nn, "min_cluster_size": mc,
            "K_min": int(sub.K.min()), "K_max": int(sub.K.max()),
            "K_mean": round(float(sub.K.mean()), 1), "K_sd": round(float(sub.K.std(ddof=0)), 2),
            "n_collapsed_runs": int((sub.K <= 3).sum()), "n_runs": int(len(sub)),
            "c_v_mean": round(float(sub.c_v.mean()), 3),
            "ami_within_embedding_mean": round(float(np.mean(within)), 3),
            "ami_within_embedding_min": round(float(np.min(within)), 3),
            # With a single embedding session there are no cross-session pairs; the
            # column is left empty rather than reported as perfect agreement.
            "ami_across_embeddings_mean": round(float(np.mean(across)), 3) if across else float("nan"),
            "ami_across_embeddings_min": round(float(np.min(across)), 3) if across else float("nan"),
        })
    summ = pd.DataFrame(summary)
    summ.to_csv(out_dir / "summary.csv", index=False)

    L = [f"# BERTopic: seed variation against embedding-session variation — run `{run_id}`", "",
         f"{len(texts)} documents, model `{args.model}`, batch size {args.batch_size}. "
         f"{len(arrays)} independent encoder sessions (one subprocess each) x {len(seeds)} clustering "
         f"seeds x {len(cells)} configuration(s). The encoder is bit-identical when called twice inside "
         "one process, so the arrays differ only by float32-level rounding across processes:", "",
         *[f"- max absolute difference, session {i} against session {j}: {d:.3g}" for i, j, d in diffs], "",
         "## Topic count per embedding session and seed", ""]
    for nn, mc in cells:
        sub = runs[(runs.n_neighbors == nn) & (runs.min_cluster_size == mc)]
        piv = sub.pivot(index="embedding", columns="seed", values="K")
        L += [f"**n_neighbors = {nn}, min_cluster_size = {mc}**", "",
              "| Embedding session | " + " | ".join(f"seed {s}" for s in piv.columns) + " |",
              "|---|" + "---|" * len(piv.columns)]
        L += ["| " + str(i) + " | " + " | ".join(str(int(v)) for v in row) + " |" for i, row in zip(piv.index, piv.values)]
        L.append("")
    L += ["## Agreement", "",
          "AMI within an embedding session is the seed effect; AMI across sessions at the same seed is "
          "the session effect. A run with three or fewer topics is counted as collapsed.", "",
          "| n_neighbors | min_cluster_size | K min–max | K mean ± sd | collapsed | c_v | AMI within (mean, min) | AMI across (mean, min) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in summ.itertuples():
        L.append(f"| {r.n_neighbors} | {r.min_cluster_size} | {r.K_min}–{r.K_max} | "
                 f"{r.K_mean} ± {r.K_sd} | {r.n_collapsed_runs} of {r.n_runs} | {r.c_v_mean} | "
                 f"{r.ami_within_embedding_mean}, {r.ami_within_embedding_min} | "
                 + ("— |" if np.isnan(r.ami_across_embeddings_mean)
                    else f"{r.ami_across_embeddings_mean}, {r.ami_across_embeddings_min} |"))
    L.append("")
    (out_dir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nwrote {out_dir.relative_to(PROJECT_ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
