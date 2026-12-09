"""Tests for src/litsynth/llm/extractor.py.

All tests run offline (no API calls). The live backend is not exercised;
its code path is covered only structurally via the mock backend and
shared validation/cache/merge logic.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from litsynth.ingestion.base import Paper
from litsynth.llm.extractor import (
    ApiSettings,
    CacheSettings,
    CostEstimationSettings,
    ExtractionSettings,
    LLMExtractionSettings,
    LLMExtractor,
    _parse_json_object,
    load_llm_settings,
    summarize_extractions,
)
from litsynth.llm.schemas import ExtractionBatch, PaperExtraction

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_settings(tmp_path: Path) -> LLMExtractionSettings:
    return LLMExtractionSettings(
        api=ApiSettings(model="claude-sonnet-4-5", max_tokens=512),
        extraction=ExtractionSettings(
            prompt_version="v1",
            min_abstract_chars=50,
            max_papers_per_run=10,
            force_refresh=False,
        ),
        cache=CacheSettings(dir=tmp_path / "llm_cache", filename="extractions.jsonl"),
        cost_estimation=CostEstimationSettings(
            input_price_per_mtok=3.0,
            output_price_per_mtok=15.0,
            chars_per_token=3.5,
            expected_output_tokens_per_paper=400,
        ),
    )


@pytest.fixture
def llm_settings(tmp_path: Path) -> LLMExtractionSettings:
    return _make_settings(tmp_path)


@pytest.fixture
def extractor(llm_settings: LLMExtractionSettings) -> LLMExtractor:
    return LLMExtractor(llm_settings)


@pytest.fixture
def papers() -> list[Paper]:
    return [
        Paper(
            uid="doi:10.1/a",
            title="Flow in chess",
            abstract=(
                "This paper examines flow experience among expert chess players, "
                "focusing on challenge-skill balance and concentration during play."
            ),
            year=2015,
            source_db="wos",
        ),
        Paper(
            uid="doi:10.1/b",
            title="Short",
            abstract="too short",  # below min_abstract_chars
            year=2016,
            source_db="wos",
        ),
        Paper(
            uid="doi:10.1/c",
            title="Education and engagement",
            abstract=(
                "Students experience intrinsic motivation when learning tasks match "
                "their skill level, consistent with Csikszentmihalyi's flow theory."
            ),
            year=2018,
            source_db="wos",
        ),
        Paper(
            uid="doi:10.1/d",
            title="No abstract",
            abstract=None,
            year=2020,
            source_db="wos",
        ),
    ]


# ---------------------------------------------------------------------------
# Test 1: load_llm_settings parses the real config file
# ---------------------------------------------------------------------------
def test_load_llm_settings_from_real_config():
    settings = load_llm_settings(Path("config/llm_extraction.yaml"))
    assert settings.api.provider == "anthropic"
    assert settings.extraction.prompt_version == "v1"
    assert settings.cost_estimation.input_price_per_mtok > 0
    assert settings.cache.filename.endswith(".jsonl")


# ---------------------------------------------------------------------------
# Test 2: estimate_cost is deterministic and positive
# ---------------------------------------------------------------------------
def test_estimate_cost(extractor: LLMExtractor, papers: list[Paper]):
    est1 = extractor.estimate_cost(papers)
    est2 = extractor.estimate_cost(papers)
    assert est1.as_dict() == est2.as_dict()
    assert est1.n_papers == len(papers)
    assert est1.total_input_tokens > 0
    assert est1.total_output_tokens == len(papers) * 400
    assert est1.total_cost_usd == pytest.approx(est1.input_cost_usd + est1.output_cost_usd)
    assert est1.total_cost_usd > 0


# ---------------------------------------------------------------------------
# Test 3: filter_papers splits correctly
# ---------------------------------------------------------------------------
def test_filter_papers_splits(extractor: LLMExtractor, papers: list[Paper]):
    to_extract, skipped, cached = extractor.filter_papers(papers, cache={})
    uids_extract = {p.uid for p in to_extract}
    uids_skip = {p.uid for p in skipped}
    assert uids_extract == {"doi:10.1/a", "doi:10.1/c"}
    assert uids_skip == {"doi:10.1/b", "doi:10.1/d"}
    assert cached == []

    # With cache: one paper already processed -> goes to `cached`
    mock_results = extractor.extract_batch_mock(to_extract)
    cache = {e.uid: e for e in mock_results}
    to_extract2, _, cached2 = extractor.filter_papers(papers, cache=cache)
    assert {p.uid for p in cached2} == {"doi:10.1/a", "doi:10.1/c"}
    assert to_extract2 == []


# ---------------------------------------------------------------------------
# Test 4: mock backend is deterministic and schema-valid
# ---------------------------------------------------------------------------
def test_extract_batch_mock_deterministic(extractor: LLMExtractor, papers: list[Paper]):
    to_extract, _, _ = extractor.filter_papers(papers, cache={})
    r1 = extractor.extract_batch_mock(to_extract)
    r2 = extractor.extract_batch_mock(to_extract)
    assert len(r1) == len(to_extract)
    for a, b in zip(r1, r2):
        assert isinstance(a, PaperExtraction)
        # extracted_at differs per call; compare everything else
        assert a.model_dump(exclude={"extracted_at"}) == b.model_dump(exclude={"extracted_at"})
    # All outputs must be schema-valid (already guaranteed by Pydantic)
    for e in r1:
        assert 0.0 <= e.extraction_confidence <= 1.0
        assert e.model.startswith("mock:")


# ---------------------------------------------------------------------------
# Test 5: cache round-trip (save -> load) is lossless
# ---------------------------------------------------------------------------
def test_cache_roundtrip(extractor: LLMExtractor, papers: list[Paper]):
    to_extract, _, _ = extractor.filter_papers(papers, cache={})
    fresh = extractor.extract_batch_mock(to_extract)
    cache_in = {e.uid: e for e in fresh}
    path = extractor.save_cache(cache_in)
    assert path.exists()

    cache_out = extractor.load_cache()
    assert set(cache_in.keys()) == set(cache_out.keys())
    for uid in cache_in:
        a = cache_in[uid].model_dump(exclude={"extracted_at"})
        b = cache_out[uid].model_dump(exclude={"extracted_at"})
        assert a == b


# ---------------------------------------------------------------------------
# Test 6: end-to-end run(mock=True) + save_results + merge_with_canonical
# ---------------------------------------------------------------------------
def test_run_end_to_end_mock(
    extractor: LLMExtractor, papers: list[Paper], tmp_path: Path
):
    batch = extractor.run(papers, run_id="testrun00", mock=True)
    assert isinstance(batch, ExtractionBatch)
    assert batch.mock is True
    assert batch.n_requested == len(papers)
    # Two papers have usable abstracts → two succeed
    assert batch.n_succeeded == 2
    assert batch.n_failed == 0

    # Persist
    out_path = extractor.save_results(batch, tmp_path / "outputs")
    assert out_path.exists()
    assert out_path.name == "extractions.json"
    assert out_path.parent.name == "llm"
    assert out_path.parent.parent.name == "testrun00"

    # Merge back onto the full canonical list
    df = extractor.merge_with_canonical(papers, batch)
    assert len(df) == len(papers)
    assert df["uid"].tolist() == [p.uid for p in papers]
    # Papers with extractions
    with_extract = df[df["has_extraction"]]
    assert set(with_extract["uid"]) == {"doi:10.1/a", "doi:10.1/c"}
    without_extract = df[~df["has_extraction"]]
    assert set(without_extract["uid"]) == {"doi:10.1/b", "doi:10.1/d"}
    assert without_extract["flow_engagement"].isna().all()

    # Summary helper works
    summary = summarize_extractions(batch)
    assert summary["n"] == 2
    assert summary["mock"] is True
    assert 0.0 <= summary["mean_confidence"] <= 1.0
    assert set(summary["flow_engagement"].keys()).issubset(
        {
            "core_construct",
            "applied_framework",
            "critique_or_extension",
            "peripheral_mention",
            "not_engaged",
        }
    )


# ---------------------------------------------------------------------------
# Test 7: JSON parser handles fenced / prose-wrapped output
# ---------------------------------------------------------------------------
def test_parse_json_object_handles_noise():
    raw = (
        "Sure, here is the JSON you asked for:\n"
        "```json\n"
        '{"uid": "x", "nested": {"a": 1, "b": [1, 2, "}"]}, "note": "close } brace inside string"}\n'
        "```\nlet me know if you need anything else."
    )
    obj = _parse_json_object(raw)
    assert obj["uid"] == "x"
    assert obj["nested"]["b"] == [1, 2, "}"]
    assert "close }" in obj["note"]

    with pytest.raises(ValueError):
        _parse_json_object("no json here at all")
    with pytest.raises(ValueError):
        _parse_json_object("")
