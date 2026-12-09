"""Seed-stability sweep for the classical topic models (NMF, LDA, LSA).

Companion to scripts/bertopic_stability_sweep.py. For each classical method
that the production run fitted, refit the model at the SELECTED number of
topics under a list of seeds and measure what moves:

  - document-assignment agreement between seeds (pairwise Adjusted Rand Index
    over argmax topic per document)
  - topic-word agreement between seeds (greedy matching of topics by the
    Jaccard overlap of their top-10 words; mean matched Jaccard)
  - c_v coherence per seed (mean ± sd), on the same tokenised corpus as the
    production grid

Inputs are read from the run directory, never recomputed:
  classical/tfidf_matrix.npz       NMF and LSA input
  classical/count_matrix.npz       LDA input (raw counts, same vocabulary)
  classical/tfidf_feature_names.json
  classical/{method}_topic_words.json   → number of topics selected
  data/processed/tokenized_{run_id}.json → texts for c_v

Model settings are read from config/models/classical.yaml so the refits are
the production fits with only the seed changed. NMF and LSA are cheap (30
seeds in seconds); LDA costs ~40 s per fit on this corpus, so it defaults to
10 seeds.

Outputs, under data/outputs/{run_id}/classical_stability/:
  runs.csv       one row per (method, seed)
  summary.csv    one row per method
  summary.md     the table for the report

Usage:
    python scripts/classical_stability.py --dataset csikszentmihalyi_v4
    python scripts/classical_stability.py --dataset csikszentmihalyi_v4 --lda-seeds 30
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
for noisy in ("gensim",):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("classical_stability")

from scripts._common import DATASET_PRESETS, PROJECT_ROOT, resolve_run_id  # noqa: E402
from scripts.bertopic_stability_sweep import DEFAULT_SEEDS  # noqa: E402  (one seed list project-wide)

TOPN = 10


def _load_tokenized(run_id: str) -> list[list[str]]:
    p = PROJECT_ROOT / "data" / "processed" / f"tokenized_{run_id}.json"
    t = json.loads(p.read_text(encoding="utf-8"))
    docs = t["documents"] if isinstance(t, dict) and "documents" in t else (
        list(t.values()) if isinstance(t, dict) else t)
    return [d["tokens"] if isinstance(d, dict) else d for d in docs]


def _coherence(words: list[list[str]], tokenized, dictionary) -> float:
    from gensim.models.coherencemodel import CoherenceModel
    words = [[w for w in tp if w in dictionary.token2id] for tp in words]
    words = [tp for tp in words if len(tp) >= 2]
    if not words:
        return float("nan")
    return float(CoherenceModel(topics=words, texts=tokenized, dictionary=dictionary,
                                coherence="c_v", topn=TOPN, processes=1).get_coherence())


def _top_words(components: np.ndarray, names: list[str]) -> list[list[str]]:
    return [[names[i] for i in np.argsort(-row)[:TOPN]] for row in components]


def _matched_jaccard(a: list[list[str]], b: list[list[str]]) -> float:
    """Greedy one-to-one matching of topics by top-word Jaccard; mean over a."""
    used: set[int] = set()
    total = 0.0
    for ta in a:
        sa = set(ta)
        best, best_j = 0.0, None
        for j, tb in enumerate(b):
            if j in used:
                continue
            sb = set(tb)
            jac = len(sa & sb) / len(sa | sb)
            if jac > best:
                best, best_j = jac, j
        total += best
        if best_j is not None:
            used.add(best_j)
    return total / max(len(a), 1)


def _fit(method: str, k: int, seed: int, X_tfidf, X_count, cfg: dict):
    """Refit one production model at (k, seed). Returns (doc_topic, components)."""
    if method == "nmf":
        from sklearn.decomposition import NMF
        c = cfg["nmf"]
        m = NMF(n_components=k, init=c["init"], solver=c["solver"], max_iter=c["max_iter"],
                tol=c["tol"], l1_ratio=c["l1_ratio"], alpha_W=c["alpha_W"], alpha_H=c["alpha_H"],
                random_state=seed)
        W = m.fit_transform(X_tfidf)
        return W, m.components_
    if method == "lsa":
        from sklearn.decomposition import TruncatedSVD
        c = cfg["lsa"]
        m = TruncatedSVD(n_components=k, n_iter=c["n_iter"], algorithm=c["algorithm"],
                         random_state=seed)
        W = m.fit_transform(X_tfidf)
        return W, m.components_
    if method == "lda":
        from sklearn.decomposition import LatentDirichletAllocation
        c = cfg["lda"]
        m = LatentDirichletAllocation(n_components=k, max_iter=c["max_iter"],
                                      learning_method=c["learning_method"],
                                      learning_offset=c["learning_offset"],
                                      doc_topic_prior=c["doc_topic_prior"],
                                      topic_word_prior=c["topic_word_prior"],
                                      random_state=seed, n_jobs=c["n_jobs"])
        W = m.fit_transform(X_count)
        return W, m.components_
    raise ValueError(method)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASET_PRESETS), required=True)
    ap.add_argument("--seeds", type=int, default=30, help="seeds for NMF and LSA (max 30)")
    ap.add_argument("--lda-seeds", type=int, default=10, help="seeds for LDA (each fit ~40 s)")
    ap.add_argument("--methods", default="nmf,lda,lsa")
    args = ap.parse_args()

    from gensim.corpora import Dictionary
    from sklearn.metrics import adjusted_mutual_info_score as ami, adjusted_rand_score as ari

    run_id, settings, _ = resolve_run_id(args.dataset)
    run_dir = PROJECT_ROOT / "data" / "outputs" / run_id
    cdir = run_dir / "classical"
    out_dir = run_dir / "classical_stability"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((PROJECT_ROOT / "config" / "models" / "classical.yaml").read_text())

    X_tfidf = sp.load_npz(cdir / "tfidf_matrix.npz")
    X_count = sp.load_npz(cdir / "count_matrix.npz") if (cdir / "count_matrix.npz").exists() else None
    names = json.loads((cdir / "tfidf_feature_names.json").read_text(encoding="utf-8"))
    tokenized = _load_tokenized(run_id)
    dictionary = Dictionary(tokenized)
    log.info("run_id=%s  tfidf=%s  count=%s", run_id, X_tfidf.shape,
             None if X_count is None else X_count.shape)

    # Extend the seed list deterministically beyond the shared ten if asked.
    seeds_all = list(DEFAULT_SEEDS) + [1000 + i for i in range(20)]
    rows, summary = [], []
    for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
        tw_path = cdir / f"{method}_topic_words.json"
        if not tw_path.exists():
            log.warning("%s: no production fit in this run (%s missing) — skipped", method, tw_path.name)
            continue
        if method == "lda" and X_count is None:
            log.warning("lda: count_matrix.npz missing (run predates the LDA fix) — skipped")
            continue
        k = len(json.loads(tw_path.read_text(encoding="utf-8")))
        seeds = seeds_all[: (args.lda_seeds if method == "lda" else args.seeds)]
        log.info("%s: K=%d, %d seeds", method.upper(), k, len(seeds))
        fits: dict[int, tuple[np.ndarray, list[list[str]]]] = {}
        for s in seeds:
            t0 = time.time()
            W, H = _fit(method, k, s, X_tfidf, X_count, cfg)
            words = _top_words(H, names)
            cv = _coherence(words, tokenized, dictionary)
            fits[s] = (W.argmax(axis=1), words)
            rows.append({"method": method, "K": k, "seed": s, "c_v": cv,
                         "largest_topic_share": float(np.bincount(fits[s][0], minlength=k).max() / W.shape[0]),
                         "seconds": round(time.time() - t0, 1)})
            log.info("  %s seed=%-5d c_v=%.3f (%.0fs)", method, s, cv, rows[-1]["seconds"])
        pairs = list(itertools.combinations(seeds, 2))
        aris = [ari(fits[a][0], fits[b][0]) for a, b in pairs]
        amis = [ami(fits[a][0], fits[b][0]) for a, b in pairs]
        jacs = [_matched_jaccard(fits[a][1], fits[b][1]) for a, b in pairs]
        cvs = [r["c_v"] for r in rows if r["method"] == method]
        base = seeds[0]
        vs_base = [ari(fits[base][0], fits[s][0]) for s in seeds[1:]]
        summary.append({
            "method": method, "K": k, "seeds": len(seeds),
            "c_v_mean": round(float(np.mean(cvs)), 4), "c_v_sd": round(float(np.std(cvs)), 4),
            "ari_pairwise_mean": round(float(np.mean(aris)), 3), "ari_pairwise_min": round(float(np.min(aris)), 3),
            "ami_pairwise_mean": round(float(np.mean(amis)), 3),
            "jaccard_top10_mean": round(float(np.mean(jacs)), 3), "jaccard_top10_min": round(float(np.min(jacs)), 3),
            f"ari_vs_seed{base}_mean": round(float(np.mean(vs_base)), 3),
            f"ari_vs_seed{base}_min": round(float(np.min(vs_base)), 3),
        })
        log.info("  %s: ARI %.3f (min %.3f) · Jaccard %.3f (min %.3f) · c_v %.3f ± %.3f",
                 method.upper(), summary[-1]["ari_pairwise_mean"], summary[-1]["ari_pairwise_min"],
                 summary[-1]["jaccard_top10_mean"], summary[-1]["jaccard_top10_min"],
                 summary[-1]["c_v_mean"], summary[-1]["c_v_sd"])

    pd.DataFrame(rows).to_csv(out_dir / "runs.csv", index=False)
    sdf = pd.DataFrame(summary)
    sdf.to_csv(out_dir / "summary.csv", index=False)
    lines = [f"# Classical seed stability — run `{run_id}`", "",
             "Each method refit at its selected K with only the seed changed; production settings "
             "from config/models/classical.yaml. ARI/AMI on argmax document assignments; Jaccard on "
             "greedily matched top-10 word lists; c_v on the production tokenised corpus.", "",
             "| method | K | seeds | c_v mean ± sd | ARI pairwise mean / min | AMI pairwise | top-10 Jaccard mean / min |",
             "|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['method'].upper()} | {s['K']} | {s['seeds']} | {s['c_v_mean']:.3f} ± {s['c_v_sd']:.3f} | "
                     f"{s['ari_pairwise_mean']:.2f} / {s['ari_pairwise_min']:.2f} | {s['ami_pairwise_mean']:.2f} | "
                     f"{s['jaccard_top10_mean']:.2f} / {s['jaccard_top10_min']:.2f} |")
    lines += ["", "Reading: ARI and Jaccard near 1 mean the seed does not matter; an LSA fit is a "
              "deterministic SVD up to the randomised solver's initialisation; NMF's nndsvda "
              "initialisation uses a randomised SVD and is therefore seed-sensitive at the margin; "
              "LDA is stochastic by construction.", ""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(sdf.to_string(index=False))
    print(f"\nwrote {out_dir.relative_to(PROJECT_ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
