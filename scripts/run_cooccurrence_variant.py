"""Run the cooccurrence pipeline with a *filter variant* and save to a
suffixed subfolder, so the production `cooccurrence/` outputs are not
touched.

Three variants, each addressing the supervisor's complaint that the
network is polluted by generic methodological vocabulary
("research", "participant", "control", "outcome", "object", "place",
"question", "relation", "order", …):

  1. **extended_stoplist** — adds ~20 generic/methodological nouns to
     the stop list before noun-phrase extraction. Low-risk, low-effort.
  2. **bigrams_only** — restricts the network to multi-word noun phrases
     (`flow_experience`, `purchase_intention`, …). Drops single-noun
     filler structurally. Aggressive but loses some legitimate single-word
     vocabulary (e.g. `creativity`, `materialism`, `gamification`).
  3. **df_cap** — drops any concept appearing in more than X% of
     documents (default 40 %). Mirrors what Leximancer does internally.

Each run writes to `data/outputs/{run_id}/cooccurrence_<variant>/` with
the same artefact set as the production `cooccurrence/` folder.

Usage:
    python scripts/run_cooccurrence_variant.py --dataset csikszentmihalyi --variant extended_stoplist
    python scripts/run_cooccurrence_variant.py --dataset csikszentmihalyi --variant bigrams_only
    python scripts/run_cooccurrence_variant.py --dataset csikszentmihalyi --variant df_cap --max-doc-freq 0.4

Or all three back-to-back:
    python scripts/run_cooccurrence_variant.py --dataset csikszentmihalyi --variant all
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import yaml
from pathlib import Path
from typing import Any

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
for noisy in ("gensim", "umap", "hdbscan", "networkx"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("cooc_var")

from scripts._common import (  # noqa: E402
    DATASET_PRESETS, PROJECT_ROOT, resolve_run_id,
)

# Extra words to add on top of src/preprocessing/stopwords.txt for the
# `extended_stoplist` variant. v1 was the supervisor's examples + obvious
# community-1 pollution. v2 adds the mid-frequency filler discovered after
# looking at the doc-frequency distribution of the curated csik corpus,
# plus publisher names that slipped through ("emerald_publishing_limited",
# "wiley_periodicals_llc", "taylor", "llc", "springer_nature_limited").
EXTRA_STOPWORDS_V1: list[str] = [
    # supervisor's verbatim examples
    "participant", "control", "outcome",
    # generic nouns observed in community 1 (consumer culture / belonging)
    "object", "place", "question", "relation", "order", "way",
    "direction", "condition", "addition",
    # generic abstract nouns common in academic writing
    "people", "individual", "thing", "person", "case",
    "context", "background", "issue", "problem",
    # measurement-related filler
    "measurement", "value", "indicator", "metric",
]
EXTRA_STOPWORDS_V2: list[str] = EXTRA_STOPWORDS_V1 + [
    # mid-frequency filler discovered from the doc-frequency printout
    # (5-15% of papers each — these aren't substantive but ranked highly)
    "time", "theory", "turn", "evidence", "insight", "work", "use",
    "scholar", "practice", "practitioner", "resource", "account",
    "decision", "part", "contrast", "everyday_life", "trading",
    # publisher / journal boilerplate that survived our earlier filtering
    "llc", "taylor", "wiley_periodicals_llc", "emerald_publishing_limited",
    "springer_nature_limited", "elsevier", "wiley", "springer",
    "publishing_limited", "publishing", "academic_press", "sage",
    "routledge", "informa", "francis",
]

# v3 (2026-08-23): "best of both worlds" — keeps single AND multiword
# concepts (unlike combined_v2) but adds two filler classes the v2 list
# missed, both observed in real outputs:
#   (a) geographic / demonym / institution proper nouns ("china",
#       "south_korea", "new_zealand", "new_york_university") — study
#       *settings*, not research themes. Matched per-part so any concept
#       containing a geo token is dropped.
#   (b) residual academic boilerplate ("journal", "researcher",
#       "recent_year", "considerable_attention", journal names).
GEO_STOPWORD_PARTS: list[str] = [
    # countries / regions / cities seen in this corpus class
    "china", "chinese", "korea", "korean", "taiwan", "japan", "japanese",
    "india", "indian", "indonesia", "malaysia", "vietnam", "thailand",
    "singapore", "pakistan", "iran", "turkey", "turkish", "germany",
    "german", "france", "french", "italy", "italian", "spain", "spanish",
    "netherlands", "dutch", "norway", "sweden", "finland", "denmark",
    "poland", "portugal", "greece", "brazil", "mexico", "canada",
    "canadian", "australia", "australian", "zealand", "america",
    "american", "usa", "europe", "european", "asia", "asian", "africa",
    "african", "england", "london", "york", "hong", "kong", "ghana",
    "nigeria", "egypt", "israel", "saudi", "arabia", "emirates", "dubai",
    # institutions as network nodes are settings, not themes
    "university",
]
EXTRA_STOPWORDS_V3: list[str] = EXTRA_STOPWORDS_V2 + GEO_STOPWORD_PARTS + [
    "journal", "researcher", "author", "article",
]
# Exact-concept drops for v3 only: dropped as whole concepts without
# banning their component words elsewhere (e.g. "academic" is dropped as
# a standalone node, but "academic_performance" would survive).
EXACT_DROP_V3: list[str] = [
    "academic", "marketing_science", "management_journal",
    "recent_year", "considerable_attention", "new_avenue",
]

# Convenience handle the rest of the script reads from; switched by variant.
EXTRA_STOPWORDS_FOR_VARIANT: list[str] = EXTRA_STOPWORDS_V1  # default — v1


def _make_variant_extractor(variant: str, max_doc_freq: float,
                            cooc_config: dict, settings: Any,
                            extra_stopwords: list[str]):
    """Build a `ConceptExtractor` whose noun-phrase extraction step is
    post-filtered according to the chosen variant.

    We subclass rather than monkey-patch — the override only touches
    `_extract_noun_phrases`, and is documented in-place. Multiple filters
    compose for the `combined_v2` variant.
    """
    from src.text_mining.cooccurrence import ConceptExtractor

    # Decide which atomic filters apply for this variant.
    stoplist_v1 = variant in ("extended_stoplist",)
    stoplist_v2 = variant in ("extended_stoplist_v2", "combined_v2")
    stoplist_v3 = variant in ("clean_v3", "combined_v3")
    multiword   = variant in ("multiword_only", "bigrams_only", "combined_v2",
                              "combined_v3")
    df_capping  = variant in ("df_cap",)
    if stoplist_v3:
        drop_set = set(w.lower() for w in EXTRA_STOPWORDS_V3)
        exact_drop = set(w.lower() for w in EXACT_DROP_V3)
    elif stoplist_v2:
        drop_set = set(w.lower() for w in EXTRA_STOPWORDS_V2)
        exact_drop = set()
    elif stoplist_v1:
        drop_set = set(w.lower() for w in EXTRA_STOPWORDS_V1)
        exact_drop = set()
    else:
        drop_set = set()
        exact_drop = set()

    class VariantExtractor(ConceptExtractor):
        def _extract_noun_phrases(self, corpus):
            doc_freq = super()._extract_noun_phrases(corpus)
            n_before = len(doc_freq)

            # 1) stoplist filter (v1 or v2). Drops any concept that IS a
            # stopword, or any multi-word concept where ANY component is a
            # stopword. (The earlier version of this check required BOTH
            # endpoints to be stopwords, which silently let through bigrams
            # like "research_flow" or "participant_observation" — i.e. the
            # vocabulary the supervisor explicitly flagged.)
            if drop_set or exact_drop:
                doc_freq = {
                    c: f for c, f in doc_freq.items()
                    if c not in drop_set
                    and c not in exact_drop
                    and not any(part in drop_set for part in c.split("_"))
                }
                log.info("  [stoplist] dropped %d concepts (%d → %d)",
                         n_before - len(doc_freq), n_before, len(doc_freq))
                n_before = len(doc_freq)

            # 2) multiword filter — keeps every noun phrase with ≥2 words
            #    (bigrams, trigrams, 4-grams alike — spaCy noun_chunks
            #    can produce any length depending on the dependency parse)
            if multiword:
                doc_freq = {c: f for c, f in doc_freq.items() if "_" in c}
                log.info("  [multiword] dropped %d single-word concepts "
                         "(%d → %d)", n_before - len(doc_freq),
                         n_before, len(doc_freq))
                n_before = len(doc_freq)

            # 3) document-frequency cap (Leximancer-style)
            if df_capping:
                n_docs = len(corpus.papers)
                cap = int(n_docs * max_doc_freq)
                kept = {c: f for c, f in doc_freq.items() if f <= cap}
                dropped = sorted([(c, f) for c, f in doc_freq.items()
                                  if f > cap], key=lambda x: -x[1])[:10]
                log.info("  [df_cap %.0f%%] cap=%d papers, dropped %d "
                         "(%d → %d). Top dropped: %s",
                         max_doc_freq * 100, cap,
                         n_before - len(kept), n_before, len(kept),
                         [c for c, _ in dropped])
                doc_freq = kept

            return doc_freq

    return VariantExtractor(cooc_config, settings)


def _drop_small_communities(result, min_size: int) -> None:
    """Remove communities below `min_size` from a CooccurrenceResult.
    Modifies the result in place: drops nodes from the graph, prunes the
    partition + community_summaries + concept_neighbours rows. Used to
    suppress singleton/noise communities (often 17 of 27 with multiword
    filtering on this corpus) so the visualization stays readable."""
    if min_size <= 1:
        return
    keep_communities = {c["id"] for c in result.community_summaries
                        if c["size"] >= min_size}
    drop_nodes = [c for c, cid in result.partition.items()
                  if cid not in keep_communities]
    if not drop_nodes:
        return
    log.info("  [min_community_size=%d] removing %d concepts in %d small "
             "communities (kept %d communities)",
             min_size, len(drop_nodes),
             len(result.community_summaries) - len(keep_communities),
             len(keep_communities))
    result.graph.remove_nodes_from(drop_nodes)
    result.partition = {c: cid for c, cid in result.partition.items()
                        if cid in keep_communities}
    result.community_summaries = [c for c in result.community_summaries
                                  if c["id"] in keep_communities]
    result.community_names = {cid: name for cid, name in
                              result.community_names.items()
                              if cid in keep_communities}
    # Prune cosine_concepts so concept_neighbours.csv (written by
    # save_outputs) doesn't reference dropped-community concepts. We slice
    # the cosine_matrix to the matching index subset so row/col order stays
    # aligned with cosine_concepts. (Earlier this was deliberately left
    # untouched, but save_outputs iterates cosine_concepts directly, so
    # rows for filtered-out concepts would leak into the supervisor's CSV.)
    if result.cosine_concepts and result.cosine_matrix is not None:
        kept_set = {c for c in result.partition}
        keep_idx = [i for i, c in enumerate(result.cosine_concepts)
                    if c in kept_set]
        if len(keep_idx) != len(result.cosine_concepts):
            result.cosine_concepts = [result.cosine_concepts[i] for i in keep_idx]
            # numpy fancy-indexing requires the index array; keep the
            # 2-axis slice symmetric so the matrix remains square.
            try:
                import numpy as _np
                idx = _np.array(keep_idx)
                result.cosine_matrix = result.cosine_matrix[idx][:, idx]
            except Exception as exc:
                log.warning("  could not slice cosine_matrix: %s", exc)


def run_variant(variant: str, max_doc_freq: float, dataset: str,
                min_community_size: int = 1) -> Path:
    """Run cooccurrence end-to-end with the chosen variant and return the
    output directory path."""
    from src.ingestion.base import ProcessedCorpus
    from src.text_mining.cooccurrence import ConceptClustering, save_outputs

    run_id, settings, _loader = resolve_run_id(dataset)

    processed_dir = PROJECT_ROOT / settings.paths.data_processed
    if not ProcessedCorpus.cache_exists(run_id, processed_dir):
        raise SystemExit(
            f"No cached corpus for {run_id}. "
            f"Run scripts/run_pipeline.py --dataset {dataset} first."
        )
    corpus = ProcessedCorpus.load(run_id, processed_dir)

    cooc_config_path = PROJECT_ROOT / "config" / "models" / "cooccurrence.yaml"
    with cooc_config_path.open() as f:
        cooc_config = yaml.safe_load(f)

    out_dir = PROJECT_ROOT / "data" / "outputs" / run_id / f"cooccurrence_{variant}"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    log.info("=== variant=%s, dataset=%s, run_id=%s ===", variant, dataset, run_id)
    extractor = _make_variant_extractor(
        variant, max_doc_freq, cooc_config, settings,
        EXTRA_STOPWORDS_FOR_VARIANT,
    )
    graph = extractor.extract(corpus)
    log.info("Graph: %d nodes, %d edges",
             graph.number_of_nodes(), graph.number_of_edges())

    clustering = ConceptClustering(cooc_config, settings)
    result = clustering.cluster(graph, corpus, run_id, out_dir)

    # Optional: drop tiny / singleton communities so the visualization
    # stays readable (multiword filtering otherwise produces 17 singletons
    # out of 27 communities on this corpus).
    _drop_small_communities(result, min_community_size)

    save_outputs(result)

    log.info("variant=%s: %d communities, saved to %s (%.1fs)",
             variant, len(result.community_summaries),
             out_dir.relative_to(project_root), time.time() - t0)
    return out_dir


def _summary_table(variants_out: dict[str, Path], project_root: Path) -> str:
    """Produce a side-by-side markdown summary of communities across
    variants. Saved as `data/outputs/{run_id}/cooccurrence_variants_summary.md`
    for the supervisor.

    The quality table at the top reads `stability_summary.json` from each
    variant directly — the same file the production cooccurrence pipeline
    writes via `bootstrap_louvain_stability()` in src/text_mining/
    cooccurrence.py. Every number is sourced; nothing is computed in this
    function. If a variant's stability file is missing the row is shown
    as `n/a` rather than inferred.
    """
    import json
    lines = ["# Cooccurrence variants — side-by-side summary", "",
             "Each section lists the top-10 concepts per community for a "
             "single variant. The production `cooccurrence/` folder is "
             "untouched and listed first as the baseline.", ""]

    # Include the production baseline first
    baseline_dir = next(iter(variants_out.values())).parent / "cooccurrence"
    if baseline_dir.exists():
        sections = [("baseline (production)", baseline_dir)] + \
                   [(v, p) for v, p in variants_out.items()]
    else:
        sections = list(variants_out.items())

    # --- Quality / stability comparison table (top of report) -------------
    # Sources: `<variant>/stability_summary.json` (modularity & ARI, written
    # by bootstrap_louvain_stability — 20 Louvain reruns at the same
    # resolution with seeds 0..19) and `<variant>/community_summary.json`
    # (final main-partition counts at seed=42).
    lines += [
        "## Quality + stability comparison",
        "",
        "All numbers below are read verbatim from each variant's "
        "`stability_summary.json` (Louvain × 20 bootstrap seeds, written by "
        "`bootstrap_louvain_stability()` in "
        "`src/text_mining/cooccurrence.py`) and `community_summary.json` "
        "(main partition at seed=42). Nothing is recomputed in this report.",
        "",
        "| Variant | Communities (main / mean ± std) | Modularity (mean ± std) | ARI to main (mean ± std) | Intra-community cosine | Source file |",
        "|---|---|---|---|---|---|",
    ]
    for variant, out_dir in sections:
        stab_path = out_dir / "stability_summary.json"
        comm_path = out_dir / "community_summary.json"
        if not stab_path.exists() or not comm_path.exists():
            lines.append(f"| {variant} | n/a | n/a | n/a | n/a | _missing_ |")
            continue
        stab = json.loads(stab_path.read_text())
        comm = json.loads(comm_path.read_text())
        n_main = len(comm)
        rel = stab_path.relative_to(project_root)
        lines.append(
            f"| {variant} "
            f"| {n_main} / {stab['n_communities_mean']:.1f} ± {stab['n_communities_std']:.2f} "
            f"| {stab['modularity_mean']:.4f} ± {stab['modularity_std']:.4f} "
            f"| {stab['mean_ari_to_main']:.4f} ± {stab['ari_to_main_std']:.4f} "
            f"| {stab['mean_intra_cosine_mean']:.4f} ± {stab['mean_intra_cosine_std']:.4f} "
            f"| `{rel}` |"
        )
    lines += ["",
              "**Metric definitions** (from "
              "`bootstrap_louvain_stability()` source):",
              "",
              "- *Communities main / mean ± std* — final partition (seed=42) "
              "and the mean across 20 bootstrap Louvain reruns at seeds 0..19.",
              "- *Modularity* — Newman modularity Q of each bootstrap run "
              "(higher = sharper community separation in the PPMI graph).",
              "- *ARI to main* — Adjusted Rand Index between the main "
              "partition and each bootstrap partition; 1.0 = identical, "
              "0.0 = no better than random. Captures *partition stability*.",
              "- *Intra-community cosine* — mean PPMI-vector cosine "
              "similarity between concept pairs inside the same community "
              "(higher = communities are semantically more compact).",
              ""]

    for variant, out_dir in sections:
        summary_path = out_dir / "community_summary.json"
        if not summary_path.exists():
            lines += [f"## {variant}", "", "_(no community_summary.json — variant failed)_", ""]
            continue
        data = json.loads(summary_path.read_text())
        lines += [f"## {variant}", "",
                  f"_{len(data)} communities; {sum(c['size'] for c in data)} concepts; "
                  f"largest size {max(c['size'] for c in data) if data else 0}_", ""]
        lines += ["| Community | Size | Top concepts |", "|---|---|---|"]
        for c in sorted(data, key=lambda x: -x["size"]):
            tops = ", ".join(c["top_concepts"][:10])
            lines.append(f"| #{c.get('id', '?')} ({c.get('name', '?')[:30]}) | "
                         f"{c['size']} | {tops} |")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASET_PRESETS), required=True)
    parser.add_argument("--variant",
                        choices=("extended_stoplist", "extended_stoplist_v2",
                                 "multiword_only", "bigrams_only",  # alias kept
                                 "df_cap", "combined_v2", "clean_v3",
                                 "combined_v3", "all"),
                        required=True,
                        help="Filter to apply. 'bigrams_only' is kept as an "
                             "alias for 'multiword_only' (the filter actually "
                             "matches every multi-word noun phrase, including "
                             "trigrams). 'combined_v2' = extended_stoplist_v2 + "
                             "multiword_only.")
    parser.add_argument("--max-doc-freq", type=float, default=0.4,
                        help="For df_cap: drop concepts in > this fraction of docs (default 0.4)")
    parser.add_argument("--min-community-size", type=int, default=1,
                        help="Drop communities with fewer than N concepts "
                             "(default 1 = no filter). Useful with "
                             "multiword/combined variants to suppress singletons.")
    args = parser.parse_args()

    if args.variant == "all":
        # 'all' now means the full set of variants worth showing the
        # supervisor side-by-side. df_cap stays in for completeness even
        # though it's a no-op on this corpus — keeps the comparison
        # honest.
        variants = ("extended_stoplist", "extended_stoplist_v2",
                    "multiword_only", "df_cap", "combined_v2")
    else:
        variants = (args.variant,)

    out_paths = {}
    for v in variants:
        try:
            # min_community_size=3 is the default for multiword/combined
            # because those variants produce singleton-heavy partitions.
            mcs = args.min_community_size
            if mcs == 1 and v in ("multiword_only", "bigrams_only",
                                  "combined_v2", "combined_v3"):
                mcs = 3
            out_paths[v] = run_variant(v, args.max_doc_freq, args.dataset,
                                       min_community_size=mcs)
        except Exception as exc:
            log.error("variant=%s failed: %s", v, exc, exc_info=True)

    if len(out_paths) >= 1:
        # Write a side-by-side summary for the supervisor
        # Located one level above any variant folder for easy discovery.
        any_out = next(iter(out_paths.values()))
        summary_path = any_out.parent / "cooccurrence_variants_summary.md"
        summary_path.write_text(_summary_table(out_paths, project_root))
        log.info("Side-by-side summary → %s",
                 summary_path.relative_to(project_root))


if __name__ == "__main__":
    main()
