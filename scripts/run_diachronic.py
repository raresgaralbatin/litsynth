"""Headless driver for the diachronic concept-drift track.

Loads the cooccurrence-track vocabulary + the ProcessedCorpus for a given
run, computes year-windowed PPMI shift for each central term, generates
top-K neighbors per window, and writes a short LLM narrative per term.

Outputs (essential only — see docs/DIACHRONIC_DRIFT_PLAN.md):
  data/outputs/<run_id>/diachronic/
    ├── drift_summary.csv
    ├── neighbors_by_year.csv
    ├── manifest.json
    ├── narratives.md          (only when llm.enable=true + provider available)
    └── viz/drift_timeline.html

Usage:
    python scripts/run_diachronic.py --dataset csikszentmihalyi
    python scripts/run_diachronic.py --dataset wilden --run-id 09d906d889fb
    python scripts/run_diachronic.py --dataset csikszentmihalyi --no-llm

The dataset name is REQUIRED so the right central-terms list is picked
from config/diachronic.yaml. ``--run-id`` defaults to the dataset's
canonical run_id (resolved via scripts/_common.py).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import DATASET_PRESETS, resolve_run_id  # noqa: E402

log = logging.getLogger("run_diachronic")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--dataset",
        choices=sorted(DATASET_PRESETS),
        required=True,
        help="Dataset name — picks the central-terms list from config.",
    )
    p.add_argument(
        "--run-id",
        default=None,
        help="Run identifier under data/outputs/. Default: resolve from dataset.",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "diachronic.yaml",
        help="Path to config/diachronic.yaml",
    )
    p.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip the LLM narrative step regardless of config.llm.enable.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce log verbosity (warnings + errors only).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # ----------------------------------------------------------------------
    # Resolve run_id + processed-corpus location.
    # ----------------------------------------------------------------------
    if args.run_id:
        run_id = args.run_id
        # Need a Settings object to locate processed/data_outputs paths.
        _, settings, _ = resolve_run_id(args.dataset)
    else:
        run_id, settings, _ = resolve_run_id(args.dataset)

    log.info("Dataset: %s | run_id: %s", args.dataset, run_id)

    processed_dir = PROJECT_ROOT / settings.paths.data_processed
    run_dir = PROJECT_ROOT / settings.paths.data_outputs / run_id
    cooc_dir = run_dir / "cooccurrence"
    out_dir = run_dir / "diachronic"

    if not cooc_dir.exists():
        log.error("Missing cooc track output at %s — run the cooccurrence "
                  "step first.", cooc_dir)
        return 2

    # ----------------------------------------------------------------------
    # Load corpus + vocab.
    # ----------------------------------------------------------------------
    from src.ingestion.base import ProcessedCorpus  # noqa: E402
    from src.text_mining.diachronic import (
        DiachronicAnalyzer,
        DiachronicSettings,
        load_cooc_concepts,
        save_diachronic_outputs,
    )

    log.info("Loading ProcessedCorpus(run_id=%s) …", run_id)
    corpus = ProcessedCorpus.load(run_id, processed_dir)
    log.info("Loaded %d papers, %d tokenized docs, vocab=%d",
             len(corpus.papers), len(corpus.tokenized_docs), len(corpus.vocab))

    concepts = load_cooc_concepts(cooc_dir)
    log.info("Cooc-track vocab: %d concepts", len(concepts))

    # ----------------------------------------------------------------------
    # Settings + analyzer.
    # ----------------------------------------------------------------------
    settings_d = DiachronicSettings.from_yaml(args.config)
    if args.no_llm:
        settings_d.llm_enable = False

    analyzer = DiachronicAnalyzer(
        corpus=corpus,
        cooc_concepts=concepts,
        settings=settings_d,
        dataset=args.dataset,
    )

    terms = analyzer.resolve_central_terms()
    if not terms:
        log.warning("No central terms found for dataset=%r — nothing to do.",
                    args.dataset)
        return 0
    log.info("Central terms: %s", terms)

    windows = analyzer.build_windows()
    log.info("Year windows (%d): %s",
             len(windows), [f"{a}-{b-1}" for a, b in windows])

    # ----------------------------------------------------------------------
    # Run + write outputs.
    # ----------------------------------------------------------------------
    log.info("Computing per-window PPMI rows and cosine signals …")
    result = analyzer.analyze()
    log.info("  drift_summary rows: %d", len(result.summary))
    log.info("  neighbors rows: %d", len(result.neighbors))

    if settings_d.llm_enable:
        log.info("Generating LLM narratives …")
        analyzer.generate_narratives(result)
    else:
        log.info("LLM narrative step: disabled.")

    written = save_diachronic_outputs(result, out_dir)
    for name, path in written.items():
        log.info("  Wrote %s -> %s", name, path.relative_to(PROJECT_ROOT))

    log.info("Done. Outputs at %s", out_dir.relative_to(PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
