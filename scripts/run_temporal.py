"""Headless driver for the temporal-analysis track (Phase 6).

Produces the per-track connectivity tables, the four-panel comparison
figure, the cross-track agreement summary, the Wilden Appendix A5
table, and the LLM temporal analysis (mock-mode if no API key) — all
saved under ``data/outputs/{run_id}/temporal/``.

Usage:
    python scripts/run_temporal.py                       # canonical K=23 run
    python scripts/run_temporal.py --run-id RUN_ID       # any other run
    python scripts/run_temporal.py --skip-llm            # don't even mock-call LLM

The temporal track depends on the cooccurrence + BERTopic + classical
outputs of the target run already being on disk. The driver fails
loudly with a clear message if any prerequisite is missing.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path so `from src...` works when run as a script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.text_mining.temporal import TemporalAnalyzer  # noqa: E402

DEFAULT_RUN_ID = "4c3f7a8047df"  # supervisor-approved K=23 partition
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_BASE = PROJECT_ROOT / "data" / "outputs"
CONFIG_PATH = PROJECT_ROOT / "config" / "temporal.yaml"

log = logging.getLogger("run_temporal")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--run-id",
        default=DEFAULT_RUN_ID,
        help=f"Run identifier under data/outputs/ (default: {DEFAULT_RUN_ID})",
    )
    p.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip LLM temporal analysis entirely (saves nothing for that section).",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce log verbosity (only warnings + errors).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    run_dir = OUTPUTS_BASE / args.run_id
    out_dir = run_dir / "temporal"
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Run: %s", args.run_id)
    log.info("Output: %s", out_dir)

    # ----------------------------------------------------------------------
    # 1. Construct the analyzer (loads + validates all prerequisite artefacts)
    # ----------------------------------------------------------------------
    analyzer = TemporalAnalyzer(
        run_id=args.run_id,
        outputs_base=OUTPUTS_BASE,
        processed_dir=PROCESSED_DIR,
        config_path=CONFIG_PATH,
    )
    log.info(
        "Analyzer ready. Years: %d–%d. %d low-confidence years.",
        analyzer.year_min, analyzer.year_max, len(analyzer.low_confidence_years),
    )

    # ----------------------------------------------------------------------
    # 2. Connectivity tables — built in memory only.
    # The disk artefacts (connectivity_<track>.{csv,parquet},
    # wilden_table_<track>.{csv,xlsx}, four_panel_comparison.png) were
    # removed on 2026-06-21 by supervisor decision. The in-memory tables
    # are still needed downstream by plot_topic_trends() and by the
    # dynamic-BERTopic step.
    # ----------------------------------------------------------------------
    log.info("Building connectivity tables for all tracks (in-memory only)…")
    all_tables = analyzer.build_all_connectivity_tables()
    log.info("Built %d in-memory connectivity tables", len(all_tables))

    # Force the non-interactive Matplotlib backend for any downstream
    # plot — the figure itself (four_panel_comparison.png) is no longer
    # produced, but other steps (trends_*.html via plotly are fine; this
    # is here for any helper that still touches matplotlib).
    import matplotlib
    matplotlib.use("Agg")

    # ----------------------------------------------------------------------
    # 2b. Dynamic BERTopic (refit on year-windowed slices) — only if the
    # saved BERTopic model directory is present. The K=23 archive lost it
    # in the cleanup; new pipeline runs (e.g. 2f93cbb3dc6e) do ship it.
    # ----------------------------------------------------------------------
    bt_model_dir = run_dir / "bertopic" / "bertopic_model"
    if bt_model_dir.exists():
        log.info("Saved BERTopic model found; running dynamic BERTopic…")
        papers_with_abs = analyzer.papers_valid[
            analyzer.papers_valid["abstract"].notna()
            & analyzer.papers_valid["abstract"].str.strip().ne("")
        ]
        abstracts = papers_with_abs["abstract"].tolist()
        years = papers_with_abs["year"].astype(int).tolist()
        dyn_result = analyzer.build_dynamic_bertopic(abstracts, years)

        # Persist
        dyn_dir = out_dir / "dynamic_bertopic"
        dyn_dir.mkdir(exist_ok=True)
        dyn_result.topics_over_time_df.to_parquet(dyn_dir / "topics_over_time.parquet")
        dyn_result.topics_over_time_df.to_csv(dyn_dir / "topics_over_time.csv", index=False)
        (dyn_dir / "manifest.json").write_text(json.dumps({
            "nr_bins": dyn_result.nr_bins,
            "bin_edges": dyn_result.bin_edges,
            "n_papers_with_abstracts": len(abstracts),
        }, indent=2))

        # Visualize
        from src.visualization.temporal_plots import plot_dynamic_bertopic
        viz_dir = out_dir / "viz"
        viz_dir.mkdir(exist_ok=True)
        # plot_dynamic_bertopic expects the full DynamicBERTopicResult
        # (it reads .topics_over_time_df + .bin_edges internally).
        dyn_fig = plot_dynamic_bertopic(dyn_result)
        dyn_fig.write_html(viz_dir / "dynamic_bertopic.html")
        log.info(
            "Wrote dynamic BERTopic: %d bins, %d rows in topics_over_time_df",
            dyn_result.nr_bins, len(dyn_result.topics_over_time_df),
        )
    else:
        log.warning(
            "No saved BERTopic model at %s — skipping dynamic BERTopic. "
            "This is normal for legacy runs whose model directory was lost.",
            bt_model_dir,
        )

    # ----------------------------------------------------------------------
    # 3. Cross-track agreement (NMI / AMI between methods over time)
    # ----------------------------------------------------------------------
    # Cross-track agreement (which fed cross_track_correlation.html and
    # gini_over_time.html) was removed on 2026-06-21 along with those two
    # visualizations. build_cross_track_agreement() and the helper
    # save_cross_track_outputs() are no longer called from the temporal
    # driver. Their orphan outputs (cross_track_agreement.json,
    # gini_by_year.csv) are also no longer generated.

    # Note: save_connectivity_outputs already writes per-track Wilden
    # tables (wilden_table_{track}.{csv,xlsx}); no separate step here.

    # ----------------------------------------------------------------------
    # 4. LLM temporal analysis
    # ----------------------------------------------------------------------
    # build_llm_temporal_analysis(extractions) requires the Track-D
    # extraction DataFrame as input — it aggregates pre-computed per-paper
    # extractions by year. We try to load the real Track-D output if it
    # exists for this run; otherwise we pass a one-row mock-flagged frame
    # so the analyzer takes its documented mock path (same as the
    # test_llm_mock_placeholder_structure fixture).
    if args.skip_llm:
        log.warning("LLM temporal analysis skipped via --skip-llm")
    else:
        import pandas as pd
        track_d_path = run_dir / "llm" / "extractions.parquet"
        if track_d_path.exists():
            log.info("Loading Track-D extractions: %s", track_d_path)
            extractions = pd.read_parquet(track_d_path)
        else:
            log.warning(
                "Track-D extractions not on disk (%s) — building mock "
                "placeholder; re-run after the LLM extraction track is "
                "executed for this corpus.",
                track_d_path,
            )
            extractions = pd.DataFrame({
                "uid": ["mock:placeholder"],
                "has_extraction": [True],
                "model": ["mock:no-track-d-output"],
                "extraction_notes": ["No data/outputs/{run_id}/llm/extractions.parquet on disk"],
            })

        llm_result = analyzer.build_llm_temporal_analysis(extractions)
        llm_dir = out_dir / "llm_temporal"
        llm_dir.mkdir(exist_ok=True)
        llm_result.flow_engagement_by_year.to_parquet(llm_dir / "flow_engagement_by_year.parquet")
        llm_result.methodology_by_year.to_parquet(llm_dir / "methodology_by_year.parquet")
        llm_result.level_of_analysis_by_year.to_parquet(llm_dir / "level_of_analysis_by_year.parquet")
        llm_result.flow_dimensions_by_year.to_parquet(llm_dir / "flow_dimensions_by_year.parquet")
        llm_result.relationship_direction_by_year.to_parquet(llm_dir / "relationship_direction_by_year.parquet")
        (llm_dir / "manifest.json").write_text(json.dumps({
            "is_mock": llm_result.is_mock,
            "track_d_path_checked": str(track_d_path),
            "track_d_present": track_d_path.exists(),
            "note": ("Mock placeholder — re-run scripts/run_temporal.py after "
                     "the LLM extraction track has been executed for this run"
                     if llm_result.is_mock
                     else "Real LLM extractions aggregated by year"),
        }, indent=2))
        log.info("Wrote LLM temporal outputs (mock=%s)", llm_result.is_mock)

    # ----------------------------------------------------------------------
    # 5. Wilden-style interactive Plotly visualizations
    # ----------------------------------------------------------------------
    log.info("Generating temporal visualizations…")
    viz_dir = out_dir / "viz"
    viz_dir.mkdir(exist_ok=True)
    from src.visualization.temporal_plots import (
        plot_topic_trends,
        plot_streamgraph,
    )
    import pandas as pd

    # 5a. Per-track topic-trend line charts (LDA excluded — supervisor
    # decision 2026-06-21). Heatmaps were removed in the same cleanup;
    # the four_panel_comparison.png is the surviving Wilden-style visual.
    TREND_TRACKS = {"cooccurrence", "bertopic", "nmf"}
    for track, ct in all_tables.items():
        if track not in TREND_TRACKS:
            continue
        plot_topic_trends(
            ct,
            settings=analyzer.settings,
            save_path=viz_dir / f"trends_{track}.html",
        )
        log.info("  wrote viz/trends_%s.html", track)

    # 5b. Streamgraph (ThemeRiver) over BERTopic doc-topics — the surviving
    # narrative-style visualization. Sankey was removed in the same cleanup.
    log.info("Loading BERTopic doc_topics + topic_labels for streamgraph…")
    bt_dir = run_dir / "bertopic"
    doc_topics = pd.read_parquet(bt_dir / "doc_topics.parquet")
    with open(bt_dir / "topic_keywords.json") as f:
        bt_keywords = json.load(f)
    # topic_keywords.json maps stringified topic id -> per-topic dict with
    # label_auto / label_llm / top-words. Fall back to top words if no label.
    topic_labels: dict[int, str] = {}
    for k, v in bt_keywords.items():
        label = v.get("label_auto") or v.get("label_llm") or ""
        if not label and "words" in v:
            label = ", ".join(w for w, _ in v["words"][:3])
        topic_labels[int(k)] = label or f"Topic {k}"

    stream_fig = plot_streamgraph(doc_topics, topic_labels=topic_labels)
    stream_fig.write_html(viz_dir / "theme_streamgraph.html")
    log.info("  wrote viz/theme_streamgraph.html")

    # ----------------------------------------------------------------------
    # 6. Metadata (record whether LLM step ran in mock mode)
    # ----------------------------------------------------------------------
    metadata_is_mock = args.skip_llm or (not args.skip_llm and llm_result.is_mock)
    analyzer.save_temporal_metadata(out_dir, is_mock=metadata_is_mock)
    log.info("Wrote metadata (is_mock=%s)", metadata_is_mock)

    # ----------------------------------------------------------------------
    # 7. Summary of what we produced
    # ----------------------------------------------------------------------
    files = sorted(out_dir.rglob("*"))
    n_files = sum(1 for p in files if p.is_file())
    total_bytes = sum(p.stat().st_size for p in files if p.is_file())
    log.info("---")
    log.info("Wrote %d files (%.1f KB) to %s", n_files, total_bytes / 1024, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
