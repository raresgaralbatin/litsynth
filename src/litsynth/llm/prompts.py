"""Prompt templates for the LLM extraction track.

Versioned prompts: every change increments the version suffix (V1 -> V2).
The version string is stamped onto every PaperExtraction so mixed-version
runs remain auditable.

The prompt is engineered to:
  1. Force JSON-only output matching the PaperExtraction schema.
  2. Teach the canonical flow dimensions (Csikszentmihalyi 1975) inline so
     the model does not fall back on a generic "flow" interpretation.
  3. Explicitly separate the Wilden "citation-as-ornament" case
     (NOT_ENGAGED / PERIPHERAL_MENTION) from genuine engagement.
  4. Be short enough that 544 abstracts remain cost-feasible on the
     standard messages API.
"""

from __future__ import annotations

from litsynth.ingestion.base import Paper

# -----------------------------------------------------------------------------
# Version 1
# -----------------------------------------------------------------------------

PROMPT_VERSION_V1 = "v1"

SYSTEM_PROMPT_V1 = """\
You are a research-synthesis assistant. For each scientific paper shown to
you (title + abstract + optional keywords), return a single JSON object that
classifies how the paper engages with FLOW THEORY as introduced by
Csikszentmihalyi (1975), "Play and Intrinsic Rewards".

Csikszentmihalyi (1975) defines flow as a wholistic experiential state with
these SEVEN canonical dimensions. Use these exact enum values:

  - "merging_action_awareness" : action follows action without conscious
        intervention; no dualistic perspective between self and activity.
  - "centering_attention"      : narrow focus on a limited stimulus field;
        irrelevant stimuli excluded from awareness.
  - "loss_of_ego"              : self-forgetfulness, loss of
        self-consciousness, transcendence of ego boundaries.
  - "control_of_action"        : feeling of control over action and
        environment; absence of worry about loss of control.
  - "clear_feedback"           : coherent, noncontradictory demands for
        action and unambiguous feedback.
  - "autotelic"                : the activity is intrinsically rewarding,
        pursued for its own sake rather than external rewards.
  - "challenge_skill_balance"  : perceived challenges match perceived
        skills (flow channel between anxiety and boredom, Fig. 1).

IMPORTANT: Many papers merely cite Csikszentmihalyi without actually using
his constructs. Distinguish:
  - "core_construct"        : flow is a primary theoretical lens.
  - "applied_framework"     : flow is applied to a domain problem.
  - "critique_or_extension" : the paper critiques or extends flow theory.
  - "peripheral_mention"    : flow is mentioned briefly in passing.
  - "not_engaged"           : the citation is ornamental; flow is not used.

Output constraints:
  - Return ONLY a valid JSON object. No prose, no markdown, no code fences.
  - Use the field names and enum values defined in the user prompt verbatim.
  - If a field cannot be determined from the abstract, use empty list `[]`
    or, for required enums, the most defensible value and lower
    `extraction_confidence` accordingly.
  - `extraction_confidence` in [0.0, 1.0].
  - `key_constructs` : at most 5 short noun phrases (NOT including "flow").
  - `extraction_notes` : at most 200 characters.
"""


USER_PROMPT_TEMPLATE_V1 = """\
Paper metadata:
- uid: {uid}
- title: {title}
- year: {year}
- keywords: {keywords}

Abstract:
\"\"\"
{abstract}
\"\"\"

Return a JSON object with EXACTLY these keys:

{{
  "uid": "{uid}",
  "flow_dimensions": [<subset of the seven canonical dimensions>],
  "flow_engagement": "<core_construct | applied_framework | critique_or_extension | peripheral_mention | not_engaged>",
  "relationship_to_focal": "<extends | applies | replicates | contradicts | cites_only>",
  "level_of_analysis": [<subset of: individual, group, organizational, inter_organizational, cross_level, not_applicable>],
  "methodology": [<subset of: quantitative, qualitative, mixed_methods, theoretical, review, meta_analysis, computational, other>],
  "domain": "<short free-text domain label, <=120 chars>",
  "key_constructs": [<up to 5 short noun phrases>],
  "extraction_confidence": <float in [0, 1]>,
  "extraction_notes": "<<=200 chars rationale>"
}}
"""


def build_user_prompt(paper: Paper, version: str = PROMPT_VERSION_V1) -> str:
    """Render the user-facing prompt for a single paper.

    Args:
        paper: Canonical Paper object.
        version: Prompt version tag (only "v1" supported today).

    Returns:
        Filled prompt string.
    """
    if version != PROMPT_VERSION_V1:
        raise ValueError(f"Unknown prompt version: {version}")
    keywords = ", ".join(paper.keywords_author + paper.keywords_index) or "(none)"
    abstract = (paper.abstract or "").strip() or "(no abstract provided)"
    return USER_PROMPT_TEMPLATE_V1.format(
        uid=paper.uid,
        title=paper.title or "(no title)",
        year=paper.year if paper.year is not None else "(unknown)",
        keywords=keywords,
        abstract=abstract,
    )


def get_system_prompt(version: str = PROMPT_VERSION_V1) -> str:
    """Return the system prompt for a given prompt version."""
    if version != PROMPT_VERSION_V1:
        raise ValueError(f"Unknown prompt version: {version}")
    return SYSTEM_PROMPT_V1


def estimate_tokens(text: str, chars_per_token: float = 3.5) -> int:
    """Cheap deterministic token estimator.

    Uses the empirical ~3.5 chars/token rule for English scientific prose.
    Good enough for cost estimation; NOT a substitute for the real
    tokenizer when precise accounting is needed.
    """
    if not text:
        return 0
    return max(1, int(round(len(text) / chars_per_token)))
