"""Pipeline stage 5: diachronic concept drift of a finished run.

Uses the co-occurrence track's concept vocabulary as the shared feature space,
computes a year-windowed PPMI neighbourhood for each central term, measures how
far it moves between windows, and (optionally) writes a short LLM narrative per
term. Outputs under ``data/outputs/{run_id}/diachronic/``:

    diachronic/
    ├── drift_summary.csv
    ├── neighbors_by_year.csv
    ├── manifest.json
    ├── narratives.md          (only when llm.enable and a provider is available)
    └── viz/drift_timeline.html

The central terms and time windows are per dataset (config/diachronic.yaml).
"""

from __future__ import annotations

import logging
from pathlib import Path

from litsynth.ingestion.base import ProcessedCorpus
from litsynth.paths import CONFIG_DIR, DATA_DIR, OUTPUTS_DIR
from litsynth.text_mining.diachronic import (
    DiachronicAnalyzer,
    DiachronicSettings,
    load_cooc_concepts,
    save_diachronic_outputs,
)

log = logging.getLogger(__name__)

DEFAULT_CONFIG: Path = CONFIG_DIR / "diachronic.yaml"


def run_diachronic(
    run_id: str,
    *,
    dataset: str,
    outputs_dir: Path = OUTPUTS_DIR,
    processed_dir: Path = DATA_DIR / "processed",
    config_path: Path = DEFAULT_CONFIG,
    use_llm: bool | None = None,
) -> Path | None:
    """Run the diachronic stage and return its output directory (None if no central terms).

    ``dataset`` is the canonical dataset name; it selects the central-terms list and
    the time windows. ``use_llm=False`` skips the narrative step whatever the config
    says; ``None`` follows ``llm.enable``.
    """
    run_dir = outputs_dir / run_id
    cooc_dir = run_dir / "cooccurrence"
    out_dir = run_dir / "diachronic"
    if not cooc_dir.exists():
        raise FileNotFoundError(
            f"Missing co-occurrence output at {cooc_dir}; run the co-occurrence track first."
        )
    log.info("Diachronic stage: run %s (dataset=%s)", run_id, dataset)

    corpus = ProcessedCorpus.load(run_id, processed_dir)
    concepts = load_cooc_concepts(cooc_dir)
    log.info("Loaded %d papers, vocab=%d; co-occurrence concepts: %d",
             len(corpus.papers), len(corpus.vocab), len(concepts))

    settings = DiachronicSettings.from_yaml(config_path)
    if use_llm is not None:
        settings.llm_enable = use_llm

    analyzer = DiachronicAnalyzer(corpus=corpus, cooc_concepts=concepts,
                                  settings=settings, dataset=dataset)
    terms = analyzer.resolve_central_terms()
    if not terms:
        log.warning("No central terms for dataset=%r; nothing to do.", dataset)
        return None
    windows = analyzer.build_windows()
    log.info("Central terms: %s; windows: %s", terms, [f"{a}-{b - 1}" for a, b in windows])

    result = analyzer.analyze()
    log.info("drift_summary rows: %d; neighbors rows: %d",
             len(result.summary), len(result.neighbors))
    if settings.llm_enable:
        analyzer.generate_narratives(result)

    for name, path in save_diachronic_outputs(result, out_dir).items():
        log.info("  wrote %s -> %s", name, path)
    return out_dir
