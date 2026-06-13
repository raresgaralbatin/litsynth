"""Strip a pipeline run folder down to the supervisor-ready file set.

The pipeline writes a lot of intermediate artefacts that are useful for
debugging / re-running but add noise for someone reading the outputs cold.
This script keeps only what the supervisor needs to (a) see the topic
assignments per paper and (b) inspect each method's topic structure.

Kept (lean set):
    papers_index.csv
    all_methods_papers.{csv,xlsx}
    run_summary.json
    cooccurrence/
        papers.csv               — per-paper primary community
        concept_network.html     — interactive pyvis network with legend
        community_summary.json   — community labels, top concepts, second-order metrics
        concept_neighbours.csv   — top-10 paradigmatic neighbours per concept (PPMI cosine)
    classical/
        {lsa,lda,nmf}_papers.csv      — per-paper assignments
        {lsa,lda,nmf}_topic_words.json — topic descriptions
        {lsa,lda,nmf}_doc_topics.parquet — kept (small) so the index can be rebuilt
        coherence_grid.html      — justifies the n_topics chosen
    bertopic/
        papers.csv               — per-paper assignments
        doc_topics.parquet       — kept (small) so the index can be rebuilt
        topic_info.csv           — per-topic id, label, size, top words
        topic_keywords.json      — topic descriptions, machine-readable
        topic_barchart.html      — interactive top-words bar chart per topic

Removed (intermediate / unused / replaced):
    * Wordcloud PNGs (LSA, LDA, NMF, BERTopic)
    * TF-IDF matrix & feature names (intermediate)
    * BERTopic safetensors model + 2-D embeddings
    * BERTopic topic_scatter, topic_heatmap, intertopic_distance HTMLs
    * Per-method coherence_grid_{lsa,lda,nmf}.csv (raw grid data)
    * Cooccurrence GEXF / JSON (redundant with HTML)
    * Cooccurrence connectivity table & heatmap (temporal-style, deferred)
    * BERTopic run_metadata.json (info already in top-level run_summary)
    * temporal/ folder (analysis paused)
    * evaluation/ folder (analysis paused)

Usage:
    python scripts/clean_for_supervisor.py --dataset flow
    python scripts/clean_for_supervisor.py --dataset wilden
    python scripts/clean_for_supervisor.py --all
    python scripts/clean_for_supervisor.py --all --dry-run
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

DATASET_PRESETS = {
    "flow":   ("config/base.yaml",        "data/raw/wos.xls",                       "config/sources/wos.yaml",    "wos"),
    "wilden": ("config/wilden_base.yaml", "data/raw/wilden_source_enhanced",         "config/sources/wos.yaml",    "wos"),
    "csikszentmihalyi": (
        "config/base.yaml",
        "data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated.csv",
        "config/sources/scopus.yaml",
        "scopus",
    ),
}


def _resolve_run_id(dataset: str) -> str:
    """Compute the run_id for a dataset preset."""
    cfg, data, src_cfg_path, loader_type = DATASET_PRESETS[dataset]
    sys.path.insert(0, str(project_root))
    from src.config import get_settings, load_source_config
    settings = get_settings(project_root / cfg)
    src_cfg = load_source_config(project_root / src_cfg_path)
    if loader_type == "scopus":
        from src.ingestion.scopus import ScopusLoader
        loader = ScopusLoader(src_cfg, settings)
    else:
        from src.ingestion.wos import WoSLoader
        loader = WoSLoader(src_cfg, settings)
    return loader.compute_run_id(
        project_root / data, project_root / src_cfg_path
    )

REMOVE_FILES: list[str] = [
    # Classical — wordclouds + intermediate TF-IDF + raw grid CSVs
    "classical/lsa_wordclouds.png",
    "classical/lda_wordclouds.png",
    "classical/nmf_wordclouds.png",
    "classical/tfidf_matrix.npz",
    "classical/tfidf_feature_names.json",
    "classical/coherence_grid_lsa.csv",
    "classical/coherence_grid_lda.csv",
    "classical/coherence_grid_nmf.csv",
    # BERTopic — extra viz that is replaced by topic_barchart + 2-D coords
    "bertopic/topic_wordclouds.png",
    "bertopic/topic_wordclouds_preview.png",
    "bertopic/embeddings_2d.npy",
    "bertopic/topic_scatter.html",
    "bertopic/topic_heatmap.html",
    "bertopic/intertopic_distance.html",
    "bertopic/run_metadata.json",
    # Cooccurrence — redundant or temporal-style
    "cooccurrence/concept_network.gexf",
    "cooccurrence/concept_network.json",
    "cooccurrence/connectivity_heatmap.png",
    # connectivity_table.csv is the cooccurrence-track years × communities
    # table — the Wilden Appendix A5 analogue, KEEP it.
    "cooccurrence/connectivity_table.parquet",   # parquet duplicates the csv
]

REMOVE_DIRS: list[str] = [
    "bertopic/bertopic_model",
    "temporal",
    "evaluation",
]


def cleanup(run_id: str, dry_run: bool = False) -> None:
    base = project_root / "data" / "outputs" / run_id
    if not base.exists():
        print(f"[skip] No run at {base}", file=sys.stderr)
        return

    print(f"\n[{run_id}]")
    if dry_run:
        print("  (dry-run — no files will actually be removed)")

    removed = 0
    for rel in REMOVE_FILES:
        p = base / rel
        if p.exists():
            print(f"  - {rel}")
            if not dry_run:
                p.unlink()
            removed += 1

    for rel in REMOVE_DIRS:
        p = base / rel
        if p.exists():
            print(f"  - {rel}/")
            if not dry_run:
                shutil.rmtree(p)
            removed += 1

    print(f"  Removed {removed} items.")

    # Show the remaining file set with sizes
    remaining_files = sorted(p for p in base.rglob("*") if p.is_file())
    total_kb = sum(p.stat().st_size for p in remaining_files) // 1024
    print(f"\n  Remaining: {len(remaining_files)} files, {total_kb} KB total")
    for p in remaining_files:
        size_kb = p.stat().st_size // 1024
        print(f"    {p.relative_to(base)}  ({size_kb} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASET_PRESETS))
    parser.add_argument("--run-id", help="Explicit run_id (overrides --dataset)")
    parser.add_argument("--all", action="store_true",
                        help="Process all known dataset presets")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be removed without removing")
    args = parser.parse_args()

    if args.all:
        for ds in sorted(DATASET_PRESETS):
            cleanup(_resolve_run_id(ds), dry_run=args.dry_run)
    elif args.run_id:
        cleanup(args.run_id, dry_run=args.dry_run)
    elif args.dataset:
        cleanup(_resolve_run_id(args.dataset), dry_run=args.dry_run)
    else:
        parser.error("Provide --dataset, --run-id, or --all")


if __name__ == "__main__":
    main()
