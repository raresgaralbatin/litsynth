"""Tests for litsynth.ingestion.paper_ids: the shared paper_id contract."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from litsynth.ingestion.base import Paper
from litsynth.ingestion.paper_ids import (
    PAPER_ID_COLUMN,
    number_papers,
    numbered_papers,
    sidecar_path,
)


class _FakeLoader:
    """Yields one Paper per CSV row, optionally skipping some rows like a real adapter."""

    def __init__(self, skip: set[int] = frozenset()) -> None:
        self.skip = skip

    def iter_papers(self, path: Path) -> Iterator[Paper]:
        lines = path.read_text(encoding="utf-8").splitlines()[1:]
        for i, line in enumerate(lines):
            if i not in self.skip:
                yield Paper(uid=f"x:{i}", title=line.split(",")[0], source_db="scopus")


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


def test_numbered_papers_follow_row_order(tmp_path: Path) -> None:
    csv = tmp_path / "corpus.csv"
    csv.write_text("Title,Year\nA,2001\nB,2002\nC,2003\n", encoding="utf-8")
    numbered = numbered_papers(_FakeLoader(), csv)
    assert [(pid, p.title) for pid, p in numbered] == [(1, "A"), (2, "B"), (3, "C")]


def test_numbered_papers_raise_when_a_row_is_skipped(tmp_path: Path) -> None:
    """A skipped row would shift every later paper_id."""
    csv = tmp_path / "corpus.csv"
    csv.write_text("Title,Year\nA,2001\nB,2002\nC,2003\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapped 2 of 3 rows"):
        numbered_papers(_FakeLoader(skip={1}), csv)
