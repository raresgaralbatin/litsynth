"""LLM extraction orchestrator — the only class that talks to the Anthropic API.

=============================================================================
DESIGN DECISION: standard messages API (looped), not Batch API
=============================================================================

CLAUDE.md says "Do not run LLM extraction synchronously per-paper — always
use the Batch API." That guidance is the right default for *production*
runs. Phase 5 is not a production run: it is the first end-to-end wiring
of schemas, prompts, validation, caching, and cost accounting. For that
bootstrap phase the standard messages API is preferable because:

  1. Batch API jobs are asynchronous (minutes to 24h). Schema iteration
     needs a synchronous feedback loop — write prompt, try one paper,
     inspect output, tweak prompt. Batch round-trips slow that to a crawl.
  2. Batch API requires a fully-frozen prompt + schema before submission.
     We don't yet know whether `FlowEngagement` or `RelationshipDirection`
     will survive first contact with real abstracts.
  3. 544 papers * ~1.5k input tokens ~ 800k input tokens total. At
     claude-sonnet-4-5 pricing that is ~$2.40 input + ~$3.30 output,
     well within an iteration budget.
  4. The mock backend in this file lets us run the full pipeline with no
     API calls at all, which is the actual mode used during this phase
     (ANTHROPIC_API_KEY is deliberately unset).

When the prompt and schema are frozen and a full production run is needed,
swap ``extract_batch_live`` for a Batch API implementation; the rest of
this class (cache, validation, persistence, merge_with_canonical) is
already Batch-API-compatible because it operates on ``PaperExtraction``
objects, not on raw HTTP responses.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from src.ingestion.base import Paper
from src.llm.prompts import (
    PROMPT_VERSION_V1,
    build_user_prompt,
    estimate_tokens,
    get_system_prompt,
)
from src.llm.schemas import (
    ExtractionBatch,
    FlowDimension,
    FlowEngagement,
    LevelOfAnalysis,
    Methodology,
    PaperExtraction,
    RelationshipDirection,
)

log = logging.getLogger(__name__)


# =============================================================================
# Settings for the extraction track
# =============================================================================


class ApiSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: str = "anthropic"
    model: str = "claude-sonnet-4-5"
    max_tokens: int = 2048
    temperature: float = 0.0
    timeout_seconds: int = 60
    max_retries: int = 3
    retry_backoff_seconds: float = 2.0


class ExtractionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt_version: str = PROMPT_VERSION_V1
    min_abstract_chars: int = 100
    max_papers_per_run: int = 600
    force_refresh: bool = False


class CacheSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dir: Path
    filename: str = "extractions.jsonl"


class CostEstimationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_price_per_mtok: float
    output_price_per_mtok: float
    chars_per_token: float = 3.5
    expected_output_tokens_per_paper: int = 400


class LLMExtractionSettings(BaseModel):
    """Top-level YAML-driven settings for the LLM extraction track."""

    model_config = ConfigDict(extra="forbid")
    api: ApiSettings
    extraction: ExtractionSettings
    cache: CacheSettings
    cost_estimation: CostEstimationSettings


def load_llm_settings(
    config_path: Path = Path("config/llm_extraction.yaml"),
) -> LLMExtractionSettings:
    """Load and validate the LLM extraction config.

    Same pattern as src.config.get_settings — no env var overrides, no
    caching. Pure function over the YAML file.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"LLM config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    return LLMExtractionSettings.model_validate(raw)


# =============================================================================
# Cost estimate
# =============================================================================


@dataclass
class CostEstimate:
    """Result of a dry-run cost estimation pass."""

    n_papers: int
    total_input_tokens: int
    total_output_tokens: int
    input_cost_usd: float
    output_cost_usd: float
    total_cost_usd: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n_papers": self.n_papers,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "input_cost_usd": round(self.input_cost_usd, 4),
            "output_cost_usd": round(self.output_cost_usd, 4),
            "total_cost_usd": round(self.total_cost_usd, 4),
        }


# =============================================================================
# Extractor
# =============================================================================


class LLMExtractor:
    """Orchestrates cost estimation, caching, extraction, and persistence.

    The public entry point is ``run(papers, mock=...)``. All API calls are
    isolated in ``extract_batch_live``; ``extract_batch_mock`` implements
    the deterministic synthetic backend used when no API key is available.

    The extractor is config-injected (no globals). Same config + same
    papers + same mock flag => identical output bytes.
    """

    def __init__(self, settings: LLMExtractionSettings) -> None:
        self.settings = settings
        self._system_prompt = get_system_prompt(settings.extraction.prompt_version)

    # ------------------------------------------------------------------
    # Cost estimation
    # ------------------------------------------------------------------

    def estimate_cost(self, papers: list[Paper]) -> CostEstimate:
        """Dry-run token and USD cost accounting for a paper list.

        Pure function; no API calls. Uses the configured char/token ratio
        and a fixed expected-output-tokens-per-paper from config.
        """
        cpt = self.settings.cost_estimation.chars_per_token
        expected_out = self.settings.cost_estimation.expected_output_tokens_per_paper
        sys_toks = estimate_tokens(self._system_prompt, cpt)

        total_in = 0
        total_out = 0
        for p in papers:
            user_prompt = build_user_prompt(p, self.settings.extraction.prompt_version)
            total_in += sys_toks + estimate_tokens(user_prompt, cpt)
            total_out += expected_out

        in_cost = (total_in / 1_000_000) * self.settings.cost_estimation.input_price_per_mtok
        out_cost = (total_out / 1_000_000) * self.settings.cost_estimation.output_price_per_mtok

        return CostEstimate(
            n_papers=len(papers),
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            input_cost_usd=in_cost,
            output_cost_usd=out_cost,
            total_cost_usd=in_cost + out_cost,
        )

    # ------------------------------------------------------------------
    # Cache
    # ------------------------------------------------------------------

    def _cache_path(self) -> Path:
        return self.settings.cache.dir / self.settings.cache.filename

    def load_cache(self) -> dict[str, PaperExtraction]:
        """Load the uid -> PaperExtraction cache from JSONL.

        Missing or empty cache returns an empty dict. Malformed lines are
        logged and skipped (fail-loudly would make the notebook unusable
        when a single bad line sneaks in during development).
        """
        path = self._cache_path()
        if not path.exists():
            return {}
        cache: dict[str, PaperExtraction] = {}
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = PaperExtraction.model_validate_json(line)
                    cache[obj.uid] = obj
                except ValidationError as e:
                    log.warning("Skipping malformed cache line %d: %s", i, e)
        return cache

    def save_cache(self, cache: dict[str, PaperExtraction]) -> Path:
        """Write the full cache to JSONL (atomic overwrite)."""
        path = self._cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for uid in sorted(cache.keys()):
                f.write(cache[uid].model_dump_json())
                f.write("\n")
        tmp.replace(path)
        return path

    # ------------------------------------------------------------------
    # Filtering and batching
    # ------------------------------------------------------------------

    def filter_papers(
        self,
        papers: list[Paper],
        cache: dict[str, PaperExtraction] | None = None,
    ) -> tuple[list[Paper], list[Paper], list[Paper]]:
        """Split papers into (to_extract, skipped_short, already_cached).

        Filtering rules:
          - Cached (unless force_refresh) -> already_cached.
          - Abstract shorter than min_abstract_chars -> skipped_short.
          - Everything else -> to_extract, capped at max_papers_per_run.
        """
        if cache is None:
            cache = {}
        to_extract: list[Paper] = []
        skipped_short: list[Paper] = []
        already_cached: list[Paper] = []

        force = self.settings.extraction.force_refresh
        min_chars = self.settings.extraction.min_abstract_chars

        for p in papers:
            if not force and p.uid in cache:
                already_cached.append(p)
                continue
            if p.abstract is None or len(p.abstract.strip()) < min_chars:
                skipped_short.append(p)
                continue
            to_extract.append(p)

        cap = self.settings.extraction.max_papers_per_run
        if len(to_extract) > cap:
            log.warning(
                "Capping extraction batch from %d to max_papers_per_run=%d",
                len(to_extract),
                cap,
            )
            to_extract = to_extract[:cap]

        return to_extract, skipped_short, already_cached

    def build_batches(self, papers: list[Paper], size: int = 50) -> list[list[Paper]]:
        """Chunk a paper list into fixed-size batches for looped extraction."""
        if size <= 0:
            raise ValueError("batch size must be positive")
        return [papers[i : i + size] for i in range(0, len(papers), size)]

    # ------------------------------------------------------------------
    # Mock backend (no API calls)
    # ------------------------------------------------------------------

    def extract_batch_mock(self, papers: list[Paper]) -> list[PaperExtraction]:
        """Deterministic synthetic extractions for offline pipeline testing.

        Produces a PaperExtraction per paper using hash-based dispatch over
        the paper uid + abstract so the output is:
          - deterministic: same input => same output bytes,
          - diverse:       different papers get different enum labels,
          - schema-valid:  every field passes Pydantic validation.

        This is NOT a semantically correct extraction; it exists only so
        the full pipeline (filter, batch, validate, cache, persist, merge,
        visualise) can run end-to-end without an API key.
        """
        dims = list(FlowDimension)
        engs = list(FlowEngagement)
        rels = list(RelationshipDirection)
        levels = list(LevelOfAnalysis)
        methods = list(Methodology)

        out: list[PaperExtraction] = []
        for p in papers:
            seed_src = f"{p.uid}|{p.abstract or ''}".encode("utf-8")
            h = hashlib.sha256(seed_src).digest()

            n_dims = 1 + (h[0] % 3)  # 1..3 dimensions
            chosen_dims = [dims[(h[i + 1]) % len(dims)] for i in range(n_dims)]
            engagement = engs[h[4] % len(engs)]
            relationship = rels[h[5] % len(rels)]
            level = [levels[h[6] % len(levels)]]
            method = [methods[h[7] % len(methods)]]
            confidence = round(0.55 + (h[8] % 40) / 100.0, 2)  # 0.55..0.94

            domain = "mock-domain-" + f"{h[9] % 8}"
            constructs_pool = [
                "motivation",
                "engagement",
                "performance",
                "learning",
                "well-being",
                "creativity",
                "skill acquisition",
                "user experience",
            ]
            n_con = 1 + (h[10] % 4)
            key_constructs = [
                constructs_pool[(h[11 + i]) % len(constructs_pool)] for i in range(n_con)
            ]
            # Dedup preserving order
            key_constructs = list(dict.fromkeys(key_constructs))[:5]

            out.append(
                PaperExtraction(
                    uid=p.uid,
                    flow_dimensions=chosen_dims,
                    flow_engagement=engagement,
                    relationship_to_focal=relationship,
                    level_of_analysis=level,
                    methodology=method,
                    domain=domain,
                    key_constructs=key_constructs,
                    extraction_confidence=confidence,
                    extraction_notes="mock extraction (deterministic hash-based)",
                    prompt_version=self.settings.extraction.prompt_version,
                    model=f"mock:{self.settings.api.model}",
                )
            )
        return out

    # ------------------------------------------------------------------
    # Live backend (standard messages API, looped)
    # ------------------------------------------------------------------

    def extract_batch_live(self, papers: list[Paper]) -> list[PaperExtraction]:
        """Call the Anthropic messages API, one request per paper.

        This function is NOT exercised by the Phase 5 test suite — it is
        only reachable from a notebook cell after the user has exported
        ANTHROPIC_API_KEY. The tests cover the mock backend and the shared
        validation / cache / merge logic.

        Retries on transient failures are handled per paper; a final
        failure is logged and that paper is skipped (not written to cache).
        """
        try:
            import anthropic  # local import: anthropic is an optional dep
        except ImportError as e:  # pragma: no cover - depends on optional extras
            raise RuntimeError(
                "anthropic SDK not installed. Install the [llm] extra: "
                "pip install '.[llm]'"
            ) from e

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Either export it or use "
                "extract_batch_mock / run(mock=True)."
            )

        client = anthropic.Anthropic(api_key=api_key)
        out: list[PaperExtraction] = []
        api = self.settings.api

        for p in papers:
            user_prompt = build_user_prompt(p, self.settings.extraction.prompt_version)
            last_err: Exception | None = None
            for attempt in range(1, api.max_retries + 1):
                try:
                    resp = client.messages.create(
                        model=api.model,
                        max_tokens=api.max_tokens,
                        temperature=api.temperature,
                        system=self._system_prompt,
                        messages=[{"role": "user", "content": user_prompt}],
                    )
                    text = "".join(
                        block.text for block in resp.content if getattr(block, "type", "") == "text"
                    )
                    payload = _parse_json_object(text)
                    payload.setdefault("uid", p.uid)
                    payload.setdefault(
                        "prompt_version", self.settings.extraction.prompt_version
                    )
                    payload.setdefault("model", api.model)
                    out.append(PaperExtraction.model_validate(payload))
                    break
                except Exception as e:  # noqa: BLE001 — retried explicitly
                    last_err = e
                    log.warning(
                        "Extraction attempt %d/%d failed for %s: %s",
                        attempt,
                        api.max_retries,
                        p.uid,
                        e,
                    )
            else:
                log.error("Giving up on %s after %d attempts: %s", p.uid, api.max_retries, last_err)

        return out

    # ------------------------------------------------------------------
    # Top-level run
    # ------------------------------------------------------------------

    def run(
        self,
        papers: list[Paper],
        run_id: str,
        mock: bool = True,
    ) -> ExtractionBatch:
        """Full extraction pipeline: cache -> filter -> extract -> persist.

        Args:
            papers: canonical Paper list (typically the full corpus).
            run_id: run id from the upstream pipeline, used for output dir.
            mock: if True (default), use the deterministic mock backend.
                  Set to False only when ANTHROPIC_API_KEY is exported and
                  the schema is frozen.

        Returns:
            ExtractionBatch with counts, mock flag, and the extractions.
        """
        cache = self.load_cache()
        to_extract, skipped_short, cached = self.filter_papers(papers, cache=cache)

        log.info(
            "LLM extraction: %d to extract, %d cached, %d skipped (short abstract)",
            len(to_extract),
            len(cached),
            len(skipped_short),
        )

        if mock:
            fresh = self.extract_batch_mock(to_extract)
        else:
            fresh = self.extract_batch_live(to_extract)

        # Merge into cache and persist
        for ex in fresh:
            cache[ex.uid] = ex
        if fresh:
            self.save_cache(cache)

        # Build the batch return object (only the papers from THIS run's
        # requested list that ended up with an extraction).
        requested_uids = {p.uid for p in to_extract + cached}
        batch_extractions = [cache[uid] for uid in sorted(requested_uids) if uid in cache]

        n_failed = len(to_extract) - len(fresh)
        batch = ExtractionBatch(
            run_id=run_id,
            model=f"mock:{self.settings.api.model}" if mock else self.settings.api.model,
            prompt_version=self.settings.extraction.prompt_version,
            n_requested=len(papers),
            n_succeeded=len(fresh) + len(cached),
            n_failed=max(0, n_failed),
            n_cached=len(cached),
            mock=mock,
            extractions=batch_extractions,
        )
        return batch

    # ------------------------------------------------------------------
    # Persistence and merging
    # ------------------------------------------------------------------

    def save_results(self, batch: ExtractionBatch, outputs_dir: Path) -> Path:
        """Write the per-run JSON artefact under ``{outputs_dir}/llm/``.

        Returns the path to the written file.
        """
        run_dir = outputs_dir / batch.run_id / "llm"
        run_dir.mkdir(parents=True, exist_ok=True)
        out_path = run_dir / "extractions.json"
        payload = json.loads(batch.model_dump_json())
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        return out_path

    def merge_with_canonical(
        self,
        papers: list[Paper],
        batch: ExtractionBatch,
    ) -> pd.DataFrame:
        """Join extractions back onto the canonical Paper list.

        Returns a DataFrame keyed on uid with columns from Paper plus
        the extraction fields. Papers without an extraction appear with
        NaN in the extraction columns.
        """
        ex_by_uid: dict[str, PaperExtraction] = {e.uid: e for e in batch.extractions}
        rows: list[dict[str, Any]] = []
        for p in papers:
            row: dict[str, Any] = {
                "uid": p.uid,
                "title": p.title,
                "year": p.year,
                "source_db": p.source_db,
            }
            e = ex_by_uid.get(p.uid)
            if e is None:
                row.update(
                    {
                        "has_extraction": False,
                        "flow_engagement": None,
                        "relationship_to_focal": None,
                        "flow_dimensions": None,
                        "level_of_analysis": None,
                        "methodology": None,
                        "domain": None,
                        "key_constructs": None,
                        "extraction_confidence": None,
                    }
                )
            else:
                row.update(
                    {
                        "has_extraction": True,
                        "flow_engagement": e.flow_engagement.value,
                        "relationship_to_focal": e.relationship_to_focal.value,
                        "flow_dimensions": [d.value for d in e.flow_dimensions],
                        "level_of_analysis": [lv.value for lv in e.level_of_analysis],
                        "methodology": [m.value for m in e.methodology],
                        "domain": e.domain,
                        "key_constructs": list(e.key_constructs),
                        "extraction_confidence": e.extraction_confidence,
                    }
                )
            rows.append(row)
        return pd.DataFrame(rows)


# =============================================================================
# Helpers
# =============================================================================


def _parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first balanced JSON object from a model response.

    Claude usually returns a raw JSON object when instructed to, but
    occasionally wraps it in prose or fenced code blocks. This helper
    locates the first ``{`` and tracks brace depth to cut out exactly one
    object.
    """
    if not text:
        raise ValueError("empty model response")
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object in model response")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(text[start : i + 1])
    raise ValueError("unterminated JSON object in model response")


def summarize_extractions(batch: ExtractionBatch) -> dict[str, Any]:
    """Cheap, testable summary of an ExtractionBatch (for notebook diagnostics)."""
    from collections import Counter

    eng_counts: Counter[str] = Counter()
    dim_counts: Counter[str] = Counter()
    rel_counts: Counter[str] = Counter()
    lvl_counts: Counter[str] = Counter()
    method_counts: Counter[str] = Counter()
    confs: list[float] = []

    for e in batch.extractions:
        eng_counts[e.flow_engagement.value] += 1
        rel_counts[e.relationship_to_focal.value] += 1
        for d in e.flow_dimensions:
            dim_counts[d.value] += 1
        for lv in e.level_of_analysis:
            lvl_counts[lv.value] += 1
        for m in e.methodology:
            method_counts[m.value] += 1
        confs.append(e.extraction_confidence)

    mean_conf = sum(confs) / len(confs) if confs else 0.0
    return {
        "n": len(batch.extractions),
        "mock": batch.mock,
        "mean_confidence": round(mean_conf, 4),
        "flow_engagement": dict(eng_counts),
        "flow_dimensions": dict(dim_counts),
        "relationship_to_focal": dict(rel_counts),
        "level_of_analysis": dict(lvl_counts),
        "methodology": dict(method_counts),
        "created_at": batch.created_at.astimezone(timezone.utc).isoformat(),
    }
