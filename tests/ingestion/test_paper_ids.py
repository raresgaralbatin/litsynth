"""Tests for litsynth.ingestion.paper_ids: the shared paper_id contract."""

from __future__ import annotations

from pathlib import Path

from litsynth.ingestion.paper_ids import PAPER_ID_COLUMN, number_papers, sidecar_path


def test_number_papers_prepends_one_based_ids(tmp_path: Path) -> None:
    csv = tmp_path / "corpus.csv"
    csv.write_text("Title,Year\nA,2001\nB,2002\nC,2003\n", encoding="utf-8")
    before = csv.read_bytes()

    frame = number_papers(csv)

    assert list(frame.columns) == [PAPER_ID_COLUMN, "Title", "Year"]
    assert frame[PAPER_ID_COLUMN].tolist() == [1, 2, 3]
    assert frame["Title"].tolist() == ["A", "B", "C"]      # row order preserved
    assert csv.read_bytes() == before                       # corpus never modified


def test_sidecar_path_uses_corpus_stem(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    assert sidecar_path(Path("data/corpora/flow_v4.csv"), run_dir) == (
        run_dir / "flow_v4_with_ids.csv")
