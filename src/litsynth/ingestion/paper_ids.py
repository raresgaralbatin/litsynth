"""The ``paper_id`` contract shared by the text-mining and bibliometric halves.

Every table either half writes identifies a paper by ``paper_id``: the 1-based
row number of the paper in the curated, citation-ranked corpus CSV
(``data/corpora/*.csv``, sorted by the curation step so that row order is
stable). Paper #N in a topic table and paper #N in a coupling network are
therefore the same paper.

The corpus CSV itself is never modified, because its bytes are part of the
run identifier. Each run instead carries a numbered copy, the *sidecar*
``{corpus_stem}_with_ids.csv``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PAPER_ID_COLUMN = "paper_id"


def number_papers(corpus_csv: Path) -> pd.DataFrame:
    """Read the corpus CSV and prepend ``paper_id`` = 1-based row number."""
    frame = pd.read_csv(corpus_csv)
    frame.insert(0, PAPER_ID_COLUMN, range(1, len(frame) + 1))
    return frame


def sidecar_path(corpus_csv: Path, run_dir: Path) -> Path:
    """Where a run keeps its numbered copy of ``corpus_csv``."""
    return run_dir / f"{corpus_csv.stem}_with_ids.csv"
