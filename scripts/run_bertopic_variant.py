"""Run a BERTopic variant (different embedding) and save to a *variant
subfolder* — without touching production `data/outputs/{run_id}/bertopic/`.

Two-step workflow:

  1. **Hyperparameter tune** the chosen embedding on the corpus
     (UMAP `n_neighbors` × HDBSCAN `min_cluster_size` × `min_samples`).
     Scored on `c_v × diversity × topic_count_penalty`.
     This is *not* embedding fine-tuning — we don't update model weights;
     we just find the best post-embedding clustering settings.
  2. **Fit BERTopic** with the tuned params on the full corpus, save all
     standard artefacts (`papers.csv`, `topic_info.csv`, `topic_keywords.json`,
     `topic_barchart.html`, `doc_topics.parquet`) to
     `data/outputs/{run_id}/bertopic_{suffix}/`.

Examples:
    # Run SPECTER2 with tuning; outputs under bertopic_specter2/
    python scripts/run_bertopic_variant.py --dataset csikszentmihalyi \\
        --embedding allenai/specter2_base --loader-kind transformers \\
        --suffix specter2

    # Run MiniLM (no transformers loader — uses sentence-transformers)
    python scripts/run_bertopic_variant.py --dataset csikszentmihalyi \\
        --embedding sentence-transformers/all-MiniLM-L6-v2 --loader-kind sbert \\
        --suffix minilm

    # Skip tuning, use specific params
    python scripts/run_bertopic_variant.py --dataset csikszentmihalyi \\
        --embedding allenai/specter2_base --loader-kind transformers \\
        --suffix specter2 --no-tune \\
        --min-cluster-size 15 --n-neighbors 20 --min-samples 5
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
for noisy in ("gensim", "umap", "hdbscan", "sentence_transformers",
              "transformers", "huggingface_hub", "httpx", "BERTopic"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("variant")

# Single source of truth for dataset paths + tuning grid; shared with
# scripts/benchmark_methods.py so the two cannot silently diverge.
from scripts._common import (  # noqa: E402
    DATASET_PRESETS, BERTOPIC_TUNE_GRID as TUNE_GRID,
    PROJECT_ROOT, resolve_run_id,
)

TOPN_FOR_COHERENCE = 10


def _embed(model_id: str, loader_kind: str, texts: list[str]) -> np.ndarray:
    """Compute embeddings using sentence-transformers or raw transformers
    + explicit mean-pool + L2-normalisation (for token encoders like SciBERT)."""
    if loader_kind == "transformers":
        import torch
        from transformers import AutoModel, AutoTokenizer
        log.info("Loading raw transformers model %s …", model_id)
        tok = AutoTokenizer.from_pretrained(model_id)
        mdl = AutoModel.from_pretrained(model_id)
        mdl.eval()
        embs = []
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                batch = texts[i:i + 16]
                enc = tok(batch, padding=True, truncation=True,
                          max_length=512, return_tensors="pt")
                out = mdl(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out.last_hidden_state * mask).sum(dim=1) / \
                         mask.sum(dim=1).clamp(min=1e-9)
                pooled = pooled / pooled.norm(p=2, dim=1, keepdim=True).clamp(min=1e-9)
                embs.append(pooled.cpu().numpy())
        return np.vstack(embs)
    # default: sbert
    from sentence_transformers import SentenceTransformer
    log.info("Loading sentence-transformer %s …", model_id)
    enc = SentenceTransformer(model_id)
    return enc.encode(texts, batch_size=32, show_progress_bar=False,
                      convert_to_numpy=True)


def _topic_diversity(top_words: list[list[str]], topn: int = TOPN_FOR_COHERENCE) -> float:
    flat = [w for tp in top_words for w in tp[:topn]]
    return len(set(flat)) / max(len(flat), 1)


def _count_penalty(n: int, lo: int = 8, hi: int = 30) -> float:
    if n < lo: return n / lo
    if n > hi: return max(0.2, hi / n)
    return 1.0


def _coherence_cv(top_words: list[list[str]],
                  tokenized: list[list[str]], dictionary) -> float:
    from gensim.models.coherencemodel import CoherenceModel
    filtered = [[w for w in tp if w in dictionary.token2id] for tp in top_words]
    filtered = [tp for tp in filtered if len(tp) >= 2]
    if not filtered:
        return float("nan")
    cm = CoherenceModel(topics=filtered, texts=tokenized, dictionary=dictionary,
                        coherence="c_v", topn=TOPN_FOR_COHERENCE, processes=1)
    return float(cm.get_coherence())


def _tune(embeddings: np.ndarray, texts: list[str],
          tokenized: list[list[str]], dictionary) -> dict:
    """Grid-search UMAP + HDBSCAN params. Returns best config + scoring details."""
    from bertopic import BERTopic
    from umap import UMAP
    from hdbscan import HDBSCAN
    cells = list(product(*TUNE_GRID.values()))
    log.info("Tuning grid: %d configurations", len(cells))
    rows = []
    for i, (mc, nn, ms) in enumerate(cells, start=1):
        t0 = time.time()
        umap = UMAP(n_neighbors=nn, n_components=5, min_dist=0.0,
                    metric="cosine", random_state=42, verbose=False, n_jobs=1)
        hdb = HDBSCAN(min_cluster_size=mc, min_samples=ms,
                      cluster_selection_method="eom", prediction_data=True,
                      core_dist_n_jobs=1)
        model = BERTopic(umap_model=umap, hdbscan_model=hdb,
                         top_n_words=TOPN_FOR_COHERENCE,
                         calculate_probabilities=False, verbose=False)
        try:
            assignments, _ = model.fit_transform(texts, embeddings=embeddings)
            topics = [[w for w, _ in model.get_topic(t)[:TOPN_FOR_COHERENCE]]
                      for t in sorted(t for t in model.get_topics() if t != -1)]
            n_topics = len(topics)
            div = _topic_diversity(topics)
            cv = _coherence_cv(topics, tokenized, dictionary) if topics else float("nan")
            outliers = sum(1 for t in assignments if t == -1)
            score = (0 if np.isnan(cv) else cv) * (0 if np.isnan(div) else div) * \
                    _count_penalty(n_topics)
        except Exception as exc:
            n_topics, cv, div, outliers, score = 0, float("nan"), float("nan"), 0, 0
            log.warning("  [%d/%d] mc=%d nn=%d ms=%d → failed: %s",
                        i, len(cells), mc, nn, ms, exc)
        rows.append({"min_cluster_size": mc, "n_neighbors": nn,
                     "min_samples": ms, "n_topics": n_topics,
                     "outliers": outliers, "c_v": cv, "diversity": div,
                     "score": score, "elapsed_s": round(time.time() - t0, 1)})
        log.info("[%2d/%d] mc=%d nn=%d ms=%d → K=%d c_v=%.3f div=%.3f score=%.3f (%.1fs)",
                 i, len(cells), mc, nn, ms, n_topics, cv, div, score,
                 time.time() - t0)
    df = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    best = df.iloc[0].to_dict()
    log.info("Tuner pick: mc=%d nn=%d ms=%d → K=%d c_v=%.3f score=%.3f",
             int(best["min_cluster_size"]), int(best["n_neighbors"]),
             int(best["min_samples"]), int(best["n_topics"]),
             best["c_v"], best["score"])
    return {"best": best, "grid": df.to_dict("records")}


def _fit_and_save(embeddings: np.ndarray, texts: list[str], uids: list[str],
                  years: list[int | None], titles: list[str], authors: list[list[str]],
                  mc: int, nn: int, ms: int, seed: int,
                  out_dir: Path) -> dict:
    """Fit a BERTopic model with the chosen params and save all standard
    artefacts to `out_dir`."""
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
    from umap import UMAP
    from hdbscan import HDBSCAN
    out_dir.mkdir(parents=True, exist_ok=True)

    # Same keyword vectoriser as production (src/text_mining/bertopic_model.py).
    # Without it BERTopic's default CountVectorizer keeps function words and the
    # topic labels come out as "0_the_of_and_to" — which is what this variant
    # runner produced before 2026-09-07.
    custom_stops = set(ENGLISH_STOP_WORDS)
    sw_path = project_root / "src" / "preprocessing" / "stopwords.txt"
    if sw_path.exists():
        custom_stops.update(
            w for line in sw_path.read_text(encoding="utf-8").splitlines()
            if (w := line.strip()) and not w.startswith("#")
        )
    vectorizer = CountVectorizer(ngram_range=(1, 3), stop_words=list(custom_stops), min_df=2)

    umap = UMAP(n_neighbors=nn, n_components=5, min_dist=0.0,
                metric="cosine", random_state=seed, verbose=False, n_jobs=1)
    hdb = HDBSCAN(min_cluster_size=mc, min_samples=ms,
                  cluster_selection_method="eom", prediction_data=True,
                  core_dist_n_jobs=1)
    model = BERTopic(umap_model=umap, hdbscan_model=hdb,
                     vectorizer_model=vectorizer,
                     top_n_words=TOPN_FOR_COHERENCE,
                     calculate_probabilities=False, verbose=False)
    log.info("Fitting BERTopic (mc=%d nn=%d ms=%d seed=%d)…", mc, nn, ms, seed)
    assignments, _ = model.fit_transform(texts, embeddings=embeddings)
    # Outlier reduction matches the production pipeline
    try:
        assignments = model.reduce_outliers(texts, assignments,
                                            strategy="distributions",
                                            threshold=0.1)
        # NB: update_topics does `self.vectorizer_model = vectorizer_model or
        # CountVectorizer(...)` — passing None SILENTLY REPLACES the fitted
        # stop-word vectoriser with a bare default, and the topic labels come
        # back as "0_the_of_and_to". Pass it through explicitly, as
        # src/text_mining/bertopic_model.py::_reduce_outliers does.
        model.update_topics(texts, topics=assignments,
                            vectorizer_model=model.vectorizer_model)
    except Exception as exc:
        log.warning("reduce_outliers failed: %s", exc)

    # --- per-paper assignments (uid, title, authors, year, topic_id, topic_label, prob)
    topic_info = model.get_topic_info()
    label_map = dict(zip(topic_info["Topic"], topic_info["Name"]))
    papers_rows = []
    for uid, title, auth, yr, t in zip(uids, titles, authors, years, assignments):
        papers_rows.append({
            "uid": uid, "title": title,
            "authors": "; ".join(auth) if auth else "",
            "year": yr, "topic_id": int(t),
            "topic_label_auto": label_map.get(t, ""),
            "is_outlier": bool(t == -1),
        })
    papers_df = pd.DataFrame(papers_rows)
    papers_df = papers_df.sort_values(["topic_id", "year"],
                                      ascending=[True, False])
    papers_df.to_csv(out_dir / "papers.csv", index=False)
    papers_df.to_parquet(out_dir / "doc_topics.parquet", index=False)

    # --- topic info CSV + keywords JSON
    topic_info.to_csv(out_dir / "topic_info.csv", index=False)
    keywords = {
        str(t): {"label_auto": label_map.get(t, ""),
                 "keywords": [w for w, _ in model.get_topic(t)],
                 "label_llm": None}
        for t in sorted(set(assignments))
    }
    (out_dir / "topic_keywords.json").write_text(
        json.dumps(keywords, indent=2, ensure_ascii=False))

    # --- topic_barchart.html (top words per topic)
    try:
        fig = model.visualize_barchart(top_n_topics=min(16, len(topic_info)))
        fig.write_html(str(out_dir / "topic_barchart.html"))
    except Exception as exc:
        log.warning("topic_barchart.html generation failed: %s", exc)

    n_topics = int((topic_info["Topic"] != -1).sum())
    n_outliers = int(sum(1 for t in assignments if t == -1))
    summary = {
        "n_topics": n_topics, "n_outliers": n_outliers,
        "outlier_pct": round(100 * n_outliers / len(assignments), 2),
        "params": {"min_cluster_size": mc, "n_neighbors": nn,
                   "min_samples": ms, "seed": seed},
    }
    log.info("Done. %d topics, %d outliers, saved to %s",
             n_topics, n_outliers, out_dir.relative_to(project_root))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASET_PRESETS), required=True)
    parser.add_argument("--embedding", required=True,
                        help="HuggingFace model id, e.g. allenai/specter2_base")
    parser.add_argument("--loader-kind", choices=("sbert", "transformers"), default="sbert")
    parser.add_argument("--suffix", required=True,
                        help="Output goes to bertopic_<suffix>/")
    parser.add_argument("--no-tune", action="store_true",
                        help="Skip the tuning grid; use --min-cluster-size etc.")
    parser.add_argument("--min-cluster-size", type=int, default=20)
    parser.add_argument("--n-neighbors", type=int, default=20)
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for UMAP / HDBSCAN")
    parser.add_argument("--research", action="store_true",
                        help="REQUIRED. Acknowledges this script is research-only — "
                             "it produces a non-canonical BERTopic variant in "
                             "bertopic_<suffix>/ that the production pipeline does "
                             "NOT use. The supervisor-approved K=23 partition "
                             "lives in bertopic/ and archive/bertopic_k23/.")
    args = parser.parse_args()

    if not args.research:
        parser.error(
            "Variant runs are research-only and gated behind --research. "
            "The supervisor-approved canonical BERTopic config is what the "
            "production pipeline (`python scripts/run_pipeline.py --dataset NAME`) "
            "already runs. Pass --research explicitly to confirm intent."
        )

    from src.ingestion.base import ProcessedCorpus
    from gensim.corpora import Dictionary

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
    texts = [((p.title + " ") if p.title else "") + p.abstract for p in papers_with_text]
    uids = [p.uid for p in papers_with_text]
    titles = [p.title for p in papers_with_text]
    authors = [p.authors for p in papers_with_text]
    years = [p.year for p in papers_with_text]
    tokenized = [corpus.tokenized_docs[u] for u in uids]
    dictionary = Dictionary(tokenized)
    log.info("%d papers, vocab %d", len(texts), len(dictionary))

    # Embed once (cached in memory across tune + fit)
    t0 = time.time()
    embeddings = _embed(args.embedding, args.loader_kind, texts)
    log.info("Embedded %d × %d in %.1fs",
             embeddings.shape[0], embeddings.shape[1], time.time() - t0)

    out_dir = project_root / "data" / "outputs" / run_id / f"bertopic_{args.suffix}"

    if args.no_tune:
        mc, nn, ms = args.min_cluster_size, args.n_neighbors, args.min_samples
        tune_summary = None
    else:
        log.info("=== Step 1: hyperparameter tuning ===")
        tune_result = _tune(embeddings, texts, tokenized, dictionary)
        best = tune_result["best"]
        mc = int(best["min_cluster_size"])
        nn = int(best["n_neighbors"])
        ms = int(best["min_samples"])
        # save the full grid + best row alongside the outputs
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "tuning_grid.json").write_text(
            json.dumps(tune_result, indent=2, default=float))
        tune_summary = best

    log.info("=== Step 2: fit with tuned params + save ===")
    summary = _fit_and_save(embeddings, texts, uids, years, titles, authors,
                            mc, nn, ms, args.seed, out_dir)
    summary["embedding"] = args.embedding
    summary["loader_kind"] = args.loader_kind
    summary["tuning"] = tune_summary
    (out_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
