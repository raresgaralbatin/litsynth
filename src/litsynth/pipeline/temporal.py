"""Pipeline stage 4: temporal analysis of a finished run.

Builds the per-track connectivity tables in memory, refits BERTopic on
year-windowed slices (dynamic topic modelling, when the saved model is present),
and writes the supervisor-facing figures and metadata under
``data/outputs/{run_id}/temporal/``:

    temporal/
    ├── dynamic_bertopic/{topics_over_time.csv,.parquet, manifest.json}
    ├── viz/trends_{cooccurrence,bertopic,nmf}.html
    ├── viz/theme_streamgraph.html
    ├── viz/dynamic_bertopic.html
    └── temporal_run_metadata.json

Requires the co-occurrence, classical and BERTopic outputs of the run; the
``TemporalAnalyzer`` fails loudly if a prerequisite artefact is missing.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from litsynth.paths import CONFIG_DIR, DATA_DIR, OUTPUTS_DIR
from litsynth.text_mining.temporal import TemporalAnalyzer

log = logging.getLogger(__name__)

DEFAULT_CONFIG: Path = CONFIG_DIR / "temporal.yaml"

# Tracks that get a per-topic trend chart. LDA is excluded (supervisor decision,
# 2026-06-21: NMF is the classical production anchor).
TREND_TRACKS: frozenset[str] = frozenset({"cooccurrence", "bertopic", "nmf"})


def run_temporal(
    run_id: str,
    *,
    dataset: str | None = None,
    outputs_dir: Path = OUTPUTS_DIR,
    processed_dir: Path = DATA_DIR / "processed",
    config_path: Path = DEFAULT_CONFIG,
) -> Path:
    """Run the temporal stage for ``run_id`` and return its output directory.

    ``dataset`` is the canonical dataset name; it selects per-dataset time windows
    (``dynamic_bertopic.windows_by_dataset`` in config/temporal.yaml).
    """
    run_dir = outputs_dir / run_id
    out_dir = run_dir / "temporal"
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("Temporal stage: run %s (dataset=%s) -> %s", run_id, dataset, out_dir)

    # 1. The analyzer loads and validates every prerequisite artefact.
    analyzer = TemporalAnalyzer(
        run_id=run_id,
        outputs_base=outputs_dir,
        processed_dir=processed_dir,
        config_path=config_path,
        dataset=dataset,
    )
    log.info("Years %d–%d; %d low-confidence years.",
             analyzer.year_min, analyzer.year_max, len(analyzer.low_confidence_years))

    # 2. Connectivity tables, in memory only: they feed the trend charts below.
    # (Their CSV/XLSX exports and the four-panel figure were dropped 2026-06-21.)
    all_tables = analyzer.build_all_connectivity_tables()
    log.info("Built %d connectivity tables", len(all_tables))

    import matplotlib

    matplotlib.use("Agg")  # headless: no helper below may open a GUI backend

    viz_dir = out_dir / "viz"
    viz_dir.mkdir(exist_ok=True)

    # 3. Dynamic BERTopic: refit topic representations per time window. Needs the
    # saved model directory, which runs before 2026-06 did not keep.
    bt_model_dir = run_dir / "bertopic" / "bertopic_model"
    if bt_model_dir.exists():
        _dynamic_bertopic(analyzer, out_dir, viz_dir)
    else:
        log.warning("No saved BERTopic model at %s; skipping dynamic BERTopic.", bt_model_dir)

    # 4. Per-track topic-trend charts and the BERTopic streamgraph.
    from litsynth.visualization.temporal_plots import plot_streamgraph, plot_topic_trends

    for track, table in all_tables.items():
        if track in TREND_TRACKS:
            plot_topic_trends(table, settings=analyzer.settings,
                              save_path=viz_dir / f"trends_{track}.html")
            log.info("  wrote viz/trends_%s.html", track)

    bt_dir = run_dir / "bertopic"
    doc_topics = pd.read_parquet(bt_dir / "doc_topics.parquet")
    bt_keywords = json.loads((bt_dir / "topic_keywords.json").read_text())
    stream_fig = plot_streamgraph(doc_topics, topic_labels=_topic_labels(bt_keywords))
    stream_fig.write_html(viz_dir / "theme_streamgraph.html")
    log.info("  wrote viz/theme_streamgraph.html")

    # 5. Metadata. is_mock is always False since the LLM-temporal step was removed
    # (2026-06-21); the key is kept so the metadata schema stays stable.
    analyzer.save_temporal_metadata(out_dir, is_mock=False)

    files = [p for p in out_dir.rglob("*") if p.is_file()]
    log.info("Wrote %d files (%.1f KB) to %s",
             len(files), sum(p.stat().st_size for p in files) / 1024, out_dir)
    return out_dir


def _dynamic_bertopic(analyzer: TemporalAnalyzer, out_dir: Path, viz_dir: Path) -> None:
    """Refit the saved BERTopic model per time window and save table + figure."""
    papers = analyzer.papers_valid
    with_abstract = papers[papers["abstract"].notna() & papers["abstract"].str.strip().ne("")]
    abstracts = with_abstract["abstract"].tolist()
    years = with_abstract["year"].astype(int).tolist()
    result = analyzer.build_dynamic_bertopic(abstracts, years)

    dyn_dir = out_dir / "dynamic_bertopic"
    dyn_dir.mkdir(exist_ok=True)
    result.topics_over_time_df.to_parquet(dyn_dir / "topics_over_time.parquet")
    result.topics_over_time_df.to_csv(dyn_dir / "topics_over_time.csv", index=False)
    (dyn_dir / "manifest.json").write_text(json.dumps({
        "nr_bins": result.nr_bins,
        "bin_edges": result.bin_edges,
        "windows": result.windows,
        "n_papers_with_abstracts": len(abstracts),
    }, indent=2))

    from litsynth.visualization.temporal_plots import plot_dynamic_bertopic

    plot_dynamic_bertopic(result).write_html(viz_dir / "dynamic_bertopic.html")
    log.info("Dynamic BERTopic: %d bins, %d rows", result.nr_bins, len(result.topics_over_time_df))


def _topic_labels(bt_keywords: dict[str, dict]) -> dict[int, str]:
    """Topic id → display label: auto label, else LLM label, else the top three words."""
    labels: dict[int, str] = {}
    for key, value in bt_keywords.items():
        label = value.get("label_auto") or value.get("label_llm") or ""
        if not label and "words" in value:
            label = ", ".join(w for w, _ in value["words"][:3])
        labels[int(key)] = label or f"Topic {key}"
    return labels
