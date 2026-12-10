"""Tests for litsynth.bibliometrics.data: Paper records → the analysis frame."""

from __future__ import annotations

import math

import pytest

from litsynth.bibliometrics.config import BibliometricsConfig, Period, RawColumns
from litsynth.bibliometrics.data import deduplicate_records, papers_to_frame
from litsynth.ingestion.base import Paper

_PERIOD = Period(start=2000, end=2001, min_shared_refs=1, min_node_degree=1,
                 min_cocitations=1, min_cocit_node_degree=1)


def _cfg(**raw_columns: str) -> BibliometricsConfig:
    return BibliometricsConfig(time_periods=(_PERIOD,), raw_columns=RawColumns(**raw_columns))


def _paper(i: int, **fields: object) -> Paper:
    base: dict = {"uid": f"scopus:{i}", "source_db": "scopus",
                  "raw": {"Source title": "J", "EID": f"2-s2.0-{i}"}}
    base.update(fields)
    return Paper(**base)


class TestPapersToFrame:
    def test_columns_and_values(self) -> None:
        paper = _paper(1, title="T", authors=["Li X.", "Brazel J.F."], year=2001,
                       citation_count=3, references=["R1, (1990)"])
        frame = papers_to_frame([(7, paper)], _cfg(journal="Source title", record_id="EID"))
        assert list(frame.columns) == ["paper_id", "eid", "title", "authors", "doi", "year",
                                       "journal", "citations", "abstract", "references"]
        row = frame.iloc[0]
        assert (row["paper_id"], row["eid"], row["journal"]) == (7, "2-s2.0-1", "J")
        assert row["authors"] == "Li X.; Brazel J.F."     # the Scopus Authors cell
        assert row["references"] == ["R1, (1990)"]

    def test_missing_values_are_nan(self) -> None:
        """As in a frame read from the CSV, so str() of a missing title is 'nan'."""
        frame = papers_to_frame([(1, _paper(1))], _cfg())
        assert all(math.isnan(frame.iloc[0][c]) for c in ("title", "authors", "abstract", "year"))

    def test_raw_columns_are_optional(self) -> None:
        frame = papers_to_frame([(1, _paper(1))], _cfg())
        assert "journal" not in frame.columns and "eid" not in frame.columns

    def test_configured_raw_column_must_exist(self) -> None:
        with pytest.raises(ValueError, match="raw_columns.journal"):
            papers_to_frame([(1, _paper(1, raw={}))], _cfg(journal="Source title"))

    def test_only_scopus_references_are_parsed(self) -> None:
        with pytest.raises(ValueError, match="'wos'"):
            papers_to_frame([(1, _paper(1, source_db="wos"))], _cfg())


class TestDeduplicateRecords:
    def test_repeated_record_id_keeps_first(self) -> None:
        papers = [(1, _paper(1)), (2, _paper(2)), (3, _paper(1))]   # 3 repeats EID of 1
        frame = deduplicate_records(papers_to_frame(papers, _cfg(record_id="EID")))
        assert frame["paper_id"].tolist() == ["1", "2"]

    def test_duplicate_paper_id_raises(self) -> None:
        frame = papers_to_frame([(1, _paper(1)), (1, _paper(2))], _cfg())
        with pytest.raises(ValueError, match="unique"):
            deduplicate_records(frame)
