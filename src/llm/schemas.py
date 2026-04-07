"""Pydantic schemas for the LLM extraction track (Phase 5).

=============================================================================
SCHEMA DESIGN RATIONALE
=============================================================================

This module defines the structured output contract between the Claude API
and the downstream analysis layer. Every field is deliberate: it either
replicates a dimension tracked by Wilden et al. (2018) or captures a
construct from Csikszentmihalyi (1975) that the unsupervised tracks
(co-occurrence, BERTopic, LDA/NMF) cannot reliably surface on their own.

Sources
-------
1. Csikszentmihalyi (1975) "Play and Intrinsic Rewards", J. Humanistic
   Psychology 15(3), 41-63. Introduces the flow construct and lists six
   original elements of the flow experience:
       (1) Merging of action and awareness
       (2) Centering of attention on a limited stimulus field
       (3) Loss of ego / self-forgetfulness
       (4) Control of action and environment
       (5) Coherent, noncontradictory demands for action and clear feedback
       (6) Autotelic nature (intrinsically rewarding)
   Figure 1 introduces the challenge-skill balance model (flow channel
   between anxiety and boredom). We treat challenge-skill balance as a
   seventh canonical dimension because nearly all modern flow research
   operationalises flow through this diagram, even though the original
   1975 article treats it as a structural precondition rather than an
   experiential element.

2. Wilden et al. (2018) "Revisiting James March (1991)". Their methodology
   is our replication target. The dimensions they track across citing
   articles are:
       - Research cluster / school of thought (we recover this from Track A)
       - Level of analysis (individual / group / organizational / ...)
       - Theoretical grounding and theme per cluster
       - Temporal evolution of concept use
   They also flag a gap: citing articles often invoke the focal construct
   without genuinely *engaging* with it (citation-as-ornament). Capturing
   this distinction — whether a paper uses flow theory as a core construct
   or merely mentions it — is the most valuable thing an LLM can do that
   keyword co-occurrence cannot.

3. CLAUDE.md non-negotiables: schema-first, fail-loudly, source-agnostic.
   All schemas here are frozen Pydantic v2 models with extra="forbid", so
   drift in the LLM output format raises on parse instead of silently
   corrupting downstream artefacts.

Field-by-field justification
----------------------------
- `uid`: mirrors Paper.uid for join-back to the canonical corpus.
- `flow_dimensions`: a multi-label list over the seven canonical dimensions.
  Multi-label because a single paper often touches multiple elements
  (e.g., "control" and "challenge-skill balance" co-occur in sports
  psychology). An empty list is meaningful — it signals that the paper
  cites Csikszentmihalyi without engaging with any specific dimension.
- `flow_engagement`: single-label categorisation of HOW the paper uses
  flow theory. Directly addresses the Wilden "citation-as-ornament" gap.
  Values: CORE_CONSTRUCT, APPLIED_FRAMEWORK, PERIPHERAL_MENTION,
  CRITIQUE_OR_EXTENSION, NOT_ENGAGED.
- `level_of_analysis`: multi-label. Wilden Table 1 tracks this; flow
  research spans individual (athletes, students), group (teams, classrooms),
  organizational (work engagement), and cross-level studies.
- `methodology`: multi-label. Wilden distinguishes empirical vs theoretical
  contributions. We refine this into QUANTITATIVE, QUALITATIVE, MIXED,
  THEORETICAL, REVIEW, META_ANALYSIS, COMPUTATIONAL.
- `domain`: free-text short label (e.g. "education", "sports",
  "HCI / game design"). Not an enum because flow research has sprawled
  into dozens of domains and an enum would need constant maintenance.
- `key_constructs`: up to 5 short noun phrases other than flow itself
  that the paper centres on. Feeds the cross-track alignment layer.
- `relationship_to_focal`: how the paper's findings relate to
  Csikszentmihalyi (1975) — EXTENDS, APPLIES, REPLICATES, CONTRADICTS,
  CITES_ONLY. Captures the epistemic stance the coupling/topic tracks miss.
- `extraction_confidence`: 0.0–1.0 self-reported by the model. Used to
  filter low-signal extractions in downstream aggregation.
- `extraction_notes`: free-text. Short (<=200 chars) rationale, useful
  for QA and for surfacing edge cases in the notebook diagnostics.
- `prompt_version` / `model`: provenance stamps so that mixed-version
  runs are detectable and re-extraction can be scoped by version.

What we deliberately DO NOT extract
-----------------------------------
- Full citations or references: already in Paper.references; the LLM
  would be a strictly worse citation parser than the WoS export.
- Numerical effect sizes or statistics: too error-prone without access
  to the full text; abstracts rarely report them completely.
- Novel theoretical claims / contributions: too open-ended to validate;
  would bloat the prompt and reduce extraction consistency.

Why frozen=True
---------------
PaperExtraction instances are cached to disk (JSONL). Treating them as
immutable value objects makes cache invalidation explicit (re-extract +
re-write) and prevents accidental in-place mutation during aggregation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


# =============================================================================
# Enums
# =============================================================================


class FlowDimension(str, Enum):
    """Canonical flow dimensions from Csikszentmihalyi (1975).

    Six original experiential elements from the article's "Elements of the
    Flow Experience" section, plus CHALLENGE_SKILL_BALANCE from Figure 1
    (the flow-channel diagram) because virtually all empirical flow research
    operationalises flow through the challenge-skill ratio.
    """

    MERGING_ACTION_AWARENESS = "merging_action_awareness"
    CENTERING_ATTENTION = "centering_attention"
    LOSS_OF_EGO = "loss_of_ego"
    CONTROL_OF_ACTION = "control_of_action"
    CLEAR_FEEDBACK = "clear_feedback"
    AUTOTELIC = "autotelic"
    CHALLENGE_SKILL_BALANCE = "challenge_skill_balance"


class LevelOfAnalysis(str, Enum):
    """Level at which the paper operationalises its constructs.

    Mirrors Wilden et al. (2018) Appendix A5 coding for level of analysis.
    """

    INDIVIDUAL = "individual"
    GROUP = "group"
    ORGANIZATIONAL = "organizational"
    INTER_ORGANIZATIONAL = "inter_organizational"
    CROSS_LEVEL = "cross_level"
    NOT_APPLICABLE = "not_applicable"


class Methodology(str, Enum):
    """Primary research method(s) used by the paper."""

    QUANTITATIVE = "quantitative"
    QUALITATIVE = "qualitative"
    MIXED_METHODS = "mixed_methods"
    THEORETICAL = "theoretical"
    REVIEW = "review"
    META_ANALYSIS = "meta_analysis"
    COMPUTATIONAL = "computational"
    OTHER = "other"


class FlowEngagement(str, Enum):
    """How deeply the paper engages with flow theory.

    Designed to surface the Wilden et al. (2018) "citation-as-ornament"
    gap: many papers cite a seminal work without genuinely using its
    constructs. This enum makes that distinction explicit.
    """

    CORE_CONSTRUCT = "core_construct"
    APPLIED_FRAMEWORK = "applied_framework"
    CRITIQUE_OR_EXTENSION = "critique_or_extension"
    PERIPHERAL_MENTION = "peripheral_mention"
    NOT_ENGAGED = "not_engaged"


class RelationshipDirection(str, Enum):
    """Epistemic stance of the paper toward Csikszentmihalyi (1975)."""

    EXTENDS = "extends"
    APPLIES = "applies"
    REPLICATES = "replicates"
    CONTRADICTS = "contradicts"
    CITES_ONLY = "cites_only"


# =============================================================================
# Core extraction schema
# =============================================================================


class PaperExtraction(BaseModel):
    """Structured LLM extraction for a single Paper.

    Immutable (frozen=True) so cached extractions cannot drift in memory.
    Unknown keys are rejected (extra="forbid") so any LLM output format
    drift is caught at parse time, not buried in downstream aggregation.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Join key back to Paper
    uid: str = Field(..., min_length=1, description="Canonical Paper.uid")

    # Flow-theoretic content
    flow_dimensions: list[FlowDimension] = Field(
        default_factory=list,
        description="Dimensions of flow the paper engages with (multi-label).",
    )
    flow_engagement: FlowEngagement = Field(
        ...,
        description="How deeply the paper engages with flow theory.",
    )
    relationship_to_focal: RelationshipDirection = Field(
        ...,
        description="Stance of the paper toward Csikszentmihalyi (1975).",
    )

    # Wilden-style metadata
    level_of_analysis: list[LevelOfAnalysis] = Field(
        default_factory=list,
        description="Level(s) at which constructs are operationalised.",
    )
    methodology: list[Methodology] = Field(
        default_factory=list,
        description="Primary research method(s) used.",
    )

    # Domain / topical anchors
    domain: str = Field(
        ...,
        max_length=120,
        description="Short domain label (e.g. 'education', 'sports psychology').",
    )
    key_constructs: list[str] = Field(
        default_factory=list,
        description="Up to 5 salient non-flow constructs centred in the paper.",
    )

    # Provenance and quality
    extraction_confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model-reported confidence in this extraction.",
    )
    extraction_notes: str = Field(
        default="",
        max_length=400,
        description="Short free-text rationale or edge-case note.",
    )
    prompt_version: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    extracted_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp of extraction.",
    )

    @field_validator("key_constructs")
    @classmethod
    def _cap_key_constructs(cls, v: list[str]) -> list[str]:
        """Enforce the 5-item cap and strip whitespace on each entry."""
        cleaned = [s.strip() for s in v if s and s.strip()]
        if len(cleaned) > 5:
            raise ValueError("key_constructs must contain at most 5 items")
        return cleaned

    @field_validator("flow_dimensions", "level_of_analysis", "methodology")
    @classmethod
    def _deduplicate(cls, v: list) -> list:
        """Multi-label fields should not contain duplicates."""
        seen: set = set()
        out: list = []
        for item in v:
            if item not in seen:
                seen.add(item)
                out.append(item)
        return out


class ExtractionBatch(BaseModel):
    """A batch of PaperExtraction results, together with run metadata.

    This is the on-disk artefact written under
    ``data/outputs/{run_id}/llm/extractions.json`` and is also the
    return value of ``LLMExtractor.run()``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    model: str
    prompt_version: str
    n_requested: int = Field(..., ge=0)
    n_succeeded: int = Field(..., ge=0)
    n_failed: int = Field(..., ge=0)
    n_cached: int = Field(..., ge=0)
    mock: bool = Field(
        default=False,
        description="True if generated by the deterministic mock backend (no API calls).",
    )
    extractions: list[PaperExtraction] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
