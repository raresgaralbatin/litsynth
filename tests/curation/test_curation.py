"""Tests for litsynth.curation: citation check, abstracts, duplicates, ranking."""

from __future__ import annotations

import pandas as pd
import pytest

from litsynth.curation import load_curation_config
from litsynth.curation.abstracts import has_real_abstract
from litsynth.curation.citations import citation_match
from litsynth.curation.config import AbstractRules, CitationRules, DuplicateRules
from litsynth.curation.duplicates import (
    duplicate_kind,
    duplicate_title_key,
    find_near_duplicates,
)
from litsynth.curation.ranking import rank_dataframe
from litsynth.curation.text import levenshtein, normalize_source_title, normalize_title

FLOW = load_curation_config("flow")
CITATION: CitationRules = FLOW.citation  # type: ignore[assignment]
TITLES = ["beyond boredom and anxiety", "flow: the psychology of optimal experience"]


class TestConfig:
    def test_both_studies_load(self) -> None:
        wilden = load_curation_config("wilden")
        assert FLOW.citation is not None and FLOW.journals is not None
        assert wilden.citation is None and wilden.journals is None
        assert wilden.duplicates == FLOW.duplicates     # same rule for both corpora

    def test_paths_are_absolute(self) -> None:
        assert FLOW.output.is_absolute() and CITATION.work_titles.is_absolute()


class TestText:
    def test_levenshtein(self) -> None:
        assert levenshtein("csikszentmihalyi", "csikszentmihalyi") == 0
        assert levenshtein("csikzentmihalyi", "csikszentmihalyi") == 1

    def test_titles(self) -> None:
        assert normalize_title("The Journal of Consumer Research") == "journal of consumer research"
        assert normalize_title("Journal of Retailing & Consumer Services") == (
            "journal of retailing and consumer services")
        assert normalize_source_title(
            "Journal of the Academy of Marketing Science: Official Publication of the AMS"
        ) == "journal of the academy of marketing science"


class TestCitationMatch:
    @pytest.mark.parametrize(("refs", "rule"), [
        ("Csikszentmihalyi M., Beyond boredom and anxiety, (1975)", "surname"),
        ("Czikszentmihalyi M., Flow, (1990)", "surname"),                 # misspelt
        ("Csíkszentmihályi M., Flow, (1990)", "surname"),                 # accents
        ("Mihaly C., Flow: the psychology of optimal experience, (1990)", "swapped_name"),
        ("Beyond boredom and anxiety, (1975)", "work_title"),             # author dropped
        ("Barnett L., Play and intrinsic rewards: a reply to Csikszentmihalyi, (1976)", ""),
        ("Davis F.D., Perceived usefulness, MIS Quarterly, (1989)", ""),
    ])
    def test_rules(self, refs: str, rule: str) -> None:
        assert citation_match(refs, TITLES, CITATION)[0] == rule

    def test_evidence_is_the_matching_reference(self) -> None:
        refs = "Davis F.D., Usefulness, (1989); Csikszentmihalyi M., Flow, (1990)"
        rule, evidence = citation_match(refs, TITLES, CITATION)
        assert rule == "surname" and evidence.startswith("csikszentmihalyi m.")

    def test_empty(self) -> None:
        assert citation_match(float("nan"), TITLES, CITATION) == ("", "")


class TestAbstracts:
    RULES = AbstractRules(sentinels=("[No abstract available]",), min_chars=20)

    @pytest.mark.parametrize(("abstract", "ok"), [
        ("[No abstract available]", False),
        ("  [No abstract available]  ", False),
        ("too short", False),
        (None, False),
        ("A real abstract that is long enough.", True),
    ])
    def test_has_real_abstract(self, abstract: object, ok: bool) -> None:
        assert has_real_abstract(abstract, self.RULES) is ok


class TestDuplicates:
    RULES = DuplicateRules(year_tolerance=1, title_similarity=0.9)

    def test_title_key_drops_reprint_prefix_and_footnote(self) -> None:
        assert duplicate_title_key("Reprint of: Flow in games 1") == "flow in games"

    def test_higher_cited_record_kept(self) -> None:
        df = pd.DataFrame({
            "Title": ["Flow in games", "Flow in games 1", "Flow in games", "Something else"],
            "Authors": ["Smith J.", "Smith J.", "Smith J.", "Smith J."],
            "Cited by": [5, 50, 7, 3],
            "Year": [2010, 2011, 2015, 2010],      # row 2 is 5 years off: not a duplicate
            "DOI": ["10.2307/1", "10.1177/1", "10.1/x", "10.1/y"],
        })
        dup_of = find_near_duplicates(df, self.RULES)
        assert dup_of.to_dict() == {0: 1}
        assert duplicate_kind(df.loc[0], df.loc[1]) == "legacy_jstor_vs_publisher_doi"


def test_rank_order() -> None:
    df = pd.DataFrame({
        "Title": ["b", "a", "c", "d"],
        "Cited by": [10, 10, 10, 99],
        "References": ["x; y", "x; y", "x", None],
        "Year": [2000, 2000, 2005, 1990],
        "DOI": ["10.2", "10.1", "10.3", "10.4"],
    })
    # 99 citations first; then equal citations by more references, newer year, DOI
    assert rank_dataframe(df)["Title"].tolist() == ["d", "a", "b", "c"]
