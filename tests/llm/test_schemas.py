"""Tests for src/litsynth/llm/schemas.py.

Exercises the Pydantic contract the LLM extraction pipeline relies on:
required fields, enum validation, list dedup/cap, confidence bounds, and
frozen immutability.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from litsynth.llm.schemas import (
    ExtractionBatch,
    FlowDimension,
    FlowEngagement,
    LevelOfAnalysis,
    Methodology,
    PaperExtraction,
    RelationshipDirection,
)


def _valid_kwargs(**overrides):
    base = dict(
        uid="doi:10.1234/a",
        flow_dimensions=[FlowDimension.AUTOTELIC, FlowDimension.CONTROL_OF_ACTION],
        flow_engagement=FlowEngagement.CORE_CONSTRUCT,
        relationship_to_focal=RelationshipDirection.APPLIES,
        level_of_analysis=[LevelOfAnalysis.INDIVIDUAL],
        methodology=[Methodology.QUANTITATIVE],
        domain="education",
        key_constructs=["motivation", "engagement"],
        extraction_confidence=0.8,
        extraction_notes="looks solid",
        prompt_version="v1",
        model="claude-sonnet-4-5",
    )
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Test 1: minimal valid PaperExtraction round-trips
# ---------------------------------------------------------------------------
def test_paper_extraction_minimal_valid_roundtrip():
    ex = PaperExtraction(**_valid_kwargs())
    dumped = ex.model_dump_json()
    restored = PaperExtraction.model_validate_json(dumped)
    assert restored.uid == ex.uid
    assert restored.flow_engagement is FlowEngagement.CORE_CONSTRUCT
    assert FlowDimension.AUTOTELIC in restored.flow_dimensions
    assert restored.extraction_confidence == 0.8
    assert restored.prompt_version == "v1"


# ---------------------------------------------------------------------------
# Test 2: missing required field raises
# ---------------------------------------------------------------------------
def test_missing_required_field_raises():
    kwargs = _valid_kwargs()
    del kwargs["flow_engagement"]
    with pytest.raises(ValidationError):
        PaperExtraction(**kwargs)


# ---------------------------------------------------------------------------
# Test 3: invalid enum values are rejected
# ---------------------------------------------------------------------------
def test_invalid_enum_rejected():
    with pytest.raises(ValidationError):
        PaperExtraction(**_valid_kwargs(flow_engagement="totally_engaged"))
    with pytest.raises(ValidationError):
        PaperExtraction(**_valid_kwargs(flow_dimensions=["not_a_dimension"]))


# ---------------------------------------------------------------------------
# Test 4: confidence bounds, list cap, dedup, frozen
# ---------------------------------------------------------------------------
def test_confidence_bounds_and_list_validators_and_frozen():
    # confidence > 1 rejected
    with pytest.raises(ValidationError):
        PaperExtraction(**_valid_kwargs(extraction_confidence=1.1))
    # confidence < 0 rejected
    with pytest.raises(ValidationError):
        PaperExtraction(**_valid_kwargs(extraction_confidence=-0.01))

    # key_constructs capped at 5
    with pytest.raises(ValidationError):
        PaperExtraction(**_valid_kwargs(key_constructs=["a", "b", "c", "d", "e", "f"]))

    # dedup: duplicate dims collapse to one
    ex = PaperExtraction(
        **_valid_kwargs(
            flow_dimensions=[FlowDimension.AUTOTELIC, FlowDimension.AUTOTELIC],
        )
    )
    assert ex.flow_dimensions == [FlowDimension.AUTOTELIC]

    # frozen: assignment raises
    with pytest.raises(ValidationError):
        ex.extraction_confidence = 0.2  # type: ignore[misc]

    # extra fields forbidden
    with pytest.raises(ValidationError):
        PaperExtraction(**_valid_kwargs(unexpected="x"))


# ---------------------------------------------------------------------------
# Test 5: ExtractionBatch aggregates extractions with valid counts
# ---------------------------------------------------------------------------
def test_extraction_batch_aggregates():
    e1 = PaperExtraction(**_valid_kwargs(uid="doi:10.1/a"))
    e2 = PaperExtraction(**_valid_kwargs(uid="doi:10.1/b"))
    batch = ExtractionBatch(
        run_id="abcdef123456",
        model="mock:claude-sonnet-4-5",
        prompt_version="v1",
        n_requested=2,
        n_succeeded=2,
        n_failed=0,
        n_cached=0,
        mock=True,
        extractions=[e1, e2],
    )
    assert batch.n_requested == 2
    assert len(batch.extractions) == 2
    assert batch.mock is True
    # round-trip
    restored = ExtractionBatch.model_validate_json(batch.model_dump_json())
    assert {e.uid for e in restored.extractions} == {"doi:10.1/a", "doi:10.1/b"}
    # negative counts rejected
    with pytest.raises(ValidationError):
        ExtractionBatch(
            run_id="r",
            model="m",
            prompt_version="v1",
            n_requested=-1,
            n_succeeded=0,
            n_failed=0,
            n_cached=0,
            extractions=[],
        )
