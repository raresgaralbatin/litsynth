"""LLM extraction track — structured metadata extraction via Claude.

See src/litsynth/llm/schemas.py for the schema design rationale and
src/litsynth/llm/extractor.py for the standard-messages-API vs Batch-API decision.
"""

from litsynth.llm.extractor import (
    CostEstimate,
    LLMExtractionSettings,
    LLMExtractor,
    load_llm_settings,
    summarize_extractions,
)
from litsynth.llm.prompts import (
    PROMPT_VERSION_V1,
    SYSTEM_PROMPT_V1,
    USER_PROMPT_TEMPLATE_V1,
    build_user_prompt,
    estimate_tokens,
    get_system_prompt,
)
from litsynth.llm.schemas import (
    ExtractionBatch,
    FlowDimension,
    FlowEngagement,
    LevelOfAnalysis,
    Methodology,
    PaperExtraction,
    RelationshipDirection,
)

__all__ = [
    "CostEstimate",
    "ExtractionBatch",
    "FlowDimension",
    "FlowEngagement",
    "LLMExtractionSettings",
    "LLMExtractor",
    "LevelOfAnalysis",
    "Methodology",
    "PROMPT_VERSION_V1",
    "PaperExtraction",
    "RelationshipDirection",
    "SYSTEM_PROMPT_V1",
    "USER_PROMPT_TEMPLATE_V1",
    "build_user_prompt",
    "estimate_tokens",
    "get_system_prompt",
    "load_llm_settings",
    "summarize_extractions",
]
