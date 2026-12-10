"""Tests for ScopusLoader: mapping a Scopus CSV row to a Paper."""

from __future__ import annotations

import pandas as pd
import pytest

from litsynth.config import Settings, load_source_config
from litsynth.ingestion.scopus import ScopusLoader
from litsynth.paths import CONFIG_DIR

DAVIS_BAGOZZI = ("Davis F.D.; Bagozzi R.P.; Warshaw P.R., User acceptance of computer "
                 "technology, Management Science, 35, 8, pp. 982-1003, (1989)")
CSIK = "Csikszentmihalyi M., Beyond boredom and anxiety, (1975)"


@pytest.fixture
def loader(test_settings: Settings) -> ScopusLoader:
    """A ScopusLoader with the real Scopus column mapping."""
    return ScopusLoader(load_source_config(CONFIG_DIR / "sources" / "scopus.yaml"), test_settings)


def _row(**cells: object) -> pd.Series:
    base = {"Title": "T", "Year": 2001, "Authors": "Smith J.", "DOI": "10.1/x",
            "EID": "2-s2.0-1", "References": None}
    base.update(cells)
    return pd.Series(base)


class TestReferences:
    def test_authors_inside_a_reference_do_not_split_it(self, loader: ScopusLoader) -> None:
        """'; ' separates references AND the authors of one reference."""
        paper = loader._row_to_paper(_row(References=f"{DAVIS_BAGOZZI}; {CSIK}"))
        assert paper.references == [DAVIS_BAGOZZI, CSIK]

    def test_whitespace_and_empty_items(self, loader: ScopusLoader) -> None:
        paper = loader._row_to_paper(_row(References=f"  {CSIK};   {DAVIS_BAGOZZI};  "))
        assert paper.references == [CSIK, DAVIS_BAGOZZI]

    def test_reference_without_year_stays_with_the_next(self, loader: ScopusLoader) -> None:
        """Only '(YYYY); ' ends a reference; a year-less one cannot be delimited."""
        undated = "Smith J., An undated manuscript"
        paper = loader._row_to_paper(_row(References=f"{undated}; {CSIK}"))
        assert paper.references == [f"{undated}; {CSIK}"]

    def test_missing_references(self, loader: ScopusLoader) -> None:
        assert loader._row_to_paper(_row(References=float("nan"))).references == []
