"""Tests for litsynth.bibliometrics.labels and .config."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from litsynth.bibliometrics.config import (
    BibliometricsConfig,
    LabelOverrides,
    default_config_path,
    load_bibliometrics_config,
)
from litsynth.bibliometrics.labels import LabelFormatter, strip_initials


class TestLabelFormatter:
    @pytest.mark.parametrize(("authors", "expected"), [
        ("Perry-Smith J.E.; Shalley C.E.; Other A.", "Perry-Smith et al. (2003)"),
        ("Perry-Smith J.E.; Shalley C.E.", "Perry-Smith & Shalley (2003)"),
        ("Perry-Smith J.E.", "Perry-Smith (2003)"),
        ("", "Unknown (2003)"),
    ])
    def test_citation(self, authors: str, expected: str) -> None:
        assert LabelFormatter().citation({"authors": authors, "year": 2003}) == expected

    def test_citation_from_cocitation_key(self) -> None:
        assert LabelFormatter().citation({"authors": "van-der-heijden h", "year": 2004}) == (
            "Van Der Heijden (2004)")

    def test_title_sentence_case_keeps_acronyms(self) -> None:
        assert LabelFormatter().title("Flow In VR Games") == "Flow in VR games"

    def test_shouty_title_is_lowered(self) -> None:
        assert LabelFormatter().title("FLOW IN GAMES") == "Flow in games"

    def test_overrides_ignore_case_and_spacing_and_report_unused(self) -> None:
        fmt = LabelFormatter(LabelOverrides(
            clusters={"flow  GAME": "Flow in games", "typo label": "never used"}))
        assert fmt.cluster("flow game") == "Flow in games"
        assert fmt.unmatched() == ["typo label"]

    def test_strip_initials(self) -> None:
        assert strip_initials("Perry-Smith J.E.") == "Perry-Smith"
        assert strip_initials("Smith") == "Smith"


class TestConfig:
    def test_flow_config_loads(self) -> None:
        cfg = load_bibliometrics_config(default_config_path("flow"))
        assert [(p.start, p.end) for p in cfg.time_periods] == [
            (1975, 2010), (2011, 2026), (1975, 2026)]
        assert "flow" in cfg.themes.extra_stop_words

    def test_unknown_key_rejected(self) -> None:
        with pytest.raises(ValidationError):
            BibliometricsConfig.model_validate({"time_periods": [], "resolutoin": 1.0})

    def test_config_is_frozen(self) -> None:
        cfg = load_bibliometrics_config(default_config_path("flow"))
        with pytest.raises(ValidationError):
            cfg.seed = 7  # type: ignore[misc]
