"""Tests for litsynth.bibliometrics.references and .text: Scopus reference parsing."""

from __future__ import annotations

from collections import Counter

import pytest

from litsynth.bibliometrics.config import BibliometricsConfig, Period
from litsynth.bibliometrics.references import (
    build_canonical_key_map,
    make_reference_key,
    parse_cited_references,
    parse_reference,
)
from litsynth.bibliometrics.text import normalize_author, normalize_text, title_fingerprint

DAVIS = (
    "Davis F.D., Perceived usefulness, perceived ease of use, and user acceptance of "
    "information technology, MIS Quarterly, 13, 3, pp. 319-340, (1989)"
)
CSIK = "Csikszentmihalyi M., Beyond boredom and anxiety, (1975)"


@pytest.fixture
def cfg() -> BibliometricsConfig:
    """Minimal valid config; only the parsing fields matter here."""
    return BibliometricsConfig(time_periods=(Period(
        start=2000, end=2001, min_shared_refs=1, min_node_degree=1,
        min_cocitations=1, min_cocit_node_degree=1,
    ),))


class TestNormalisation:
    def test_normalize_text_strips_accents_and_spaces(self) -> None:
        assert normalize_text("  Csíkszentmihályi   M. ") == "csikszentmihalyi m."

    @pytest.mark.parametrize(("raw", "key"), [
        ("Davis F.D.", "davis|fd"),
        ("van der Heijden H.", "van-der-heijden|h"),
        ("Smith J. Jr.", "smith|j"),
        ("Anonymous", ""),
    ])
    def test_normalize_author(self, raw: str, key: str) -> None:
        assert normalize_author(raw) == key

    def test_title_fingerprint_ignores_punctuation(self) -> None:
        assert title_fingerprint("Flow: the psychology’s view") == title_fingerprint(
            "Flow the psychologys view")


class TestParseReference:
    def test_journal_reference(self) -> None:
        parsed = parse_reference(DAVIS)
        assert parsed.author == "Davis F.D."
        assert parsed.year == "1989"
        assert parsed.title == ("Perceived usefulness, perceived ease of use, and user "
                                "acceptance of information technology")
        assert parsed.source == "MIS Quarterly"

    def test_book_without_source(self) -> None:
        parsed = parse_reference(CSIK)
        assert (parsed.author, parsed.year, parsed.title, parsed.source) == (
            "Csikszentmihalyi M.", "1975", "Beyond boredom and anxiety", None)


class TestReferenceKeys:
    def test_key_format(self, cfg: BibliometricsConfig) -> None:
        stats: Counter = Counter()
        assert make_reference_key(CSIK, stats, cfg) == (
            "csikszentmihalyi m|1975|beyond boredom and anxiety")
        assert stats["native_keys"] == 1

    def test_reference_without_year_is_discarded(self, cfg: BibliometricsConfig) -> None:
        stats: Counter = Counter()
        assert make_reference_key("Smith J., Some untitled manuscript", stats, cfg) is None
        assert stats["discarded_refs"] == 1

    def test_reference_list_to_keys(self, cfg: BibliometricsConfig) -> None:
        """Paper.references (already split by the Scopus adapter) → one key each."""
        keys = parse_cited_references([CSIK, DAVIS], Counter(), cfg)
        assert {k.split("|")[0] for k in keys} == {"csikszentmihalyi m", "davis fd"}

    def test_no_references(self, cfg: BibliometricsConfig) -> None:
        assert parse_cited_references([], Counter(), cfg) == set()


class TestDeduplication:
    def test_near_identical_titles_merge_onto_longest(self) -> None:
        a = "csikszentmihalyi m|1975|beyond boredom and anxiety"
        b = "csikszentmihalyi m|2000|beyond boredom and anxiety: experiencing flow"
        c = "csikszentmihalyi m|1990|flow: the psychology of optimal experience"
        mapping = build_canonical_key_map([a, b, c], threshold=60)
        assert mapping[a] == b          # same work, the longer title represents it
        assert mapping[b] == b
        assert mapping[c] == c          # different work stays separate

    def test_different_surnames_never_merge(self) -> None:
        a = "smith j|2001|the same title here"
        b = "jones k|2001|the same title here"
        mapping = build_canonical_key_map([a, b], threshold=50)
        assert mapping == {a: a, b: b}
