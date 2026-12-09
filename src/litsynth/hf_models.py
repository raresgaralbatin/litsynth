"""Hugging Face models the pipeline needs: list them, check the cache, download them.

The analysis code never downloads at run time on purpose: the RAG path sets
``HF_HUB_OFFLINE=1`` (see ``litsynth._fork_safety``) so a query never stalls on
the network, and a run must not depend on what a model hub serves that day.
Models are therefore fetched once, explicitly, with ``litsynth models download``.

The list is read from configuration, not hard-coded, so a model swapped in a
YAML file is picked up here automatically:

- ``config/models/<study>/bertopic.yaml``: ``embeddings.model_name`` and
  ``embeddings.fallback_model`` (bi-encoders that embed the corpus).
- ``config/rag.yaml``: ``retrieval.dense.model`` / ``fallback_model`` (query
  encoder) and ``retrieval.rerank.model`` (cross-encoder reranker).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from litsynth.paths import CONFIG_DIR

logger = logging.getLogger(__name__)

ModelKind = Literal["bi-encoder", "cross-encoder"]


@dataclass(frozen=True)
class HFModel:
    """One Hugging Face model and where the configuration uses it."""

    name: str
    kind: ModelKind
    used_by: tuple[str, ...]

    @property
    def repo_id(self) -> str:
        """Full hub id; sentence-transformers short names live under its namespace."""
        return hub_repo_id(self.name)


def hub_repo_id(name: str) -> str:
    """Map a sentence-transformers short name (``all-MiniLM-L6-v2``) to its hub id."""
    return name if "/" in name else f"sentence-transformers/{name}"


def configured_models(config_dir: Path = CONFIG_DIR) -> list[HFModel]:
    """Every model named in the BERTopic and RAG configs, deduplicated by name."""
    uses: dict[tuple[str, ModelKind], list[str]] = {}

    def _add(name: str | None, kind: ModelKind, where: str) -> None:
        if name:
            uses.setdefault((name, kind), []).append(where)

    for path in sorted((config_dir / "models").glob("*/bertopic.yaml")):
        emb = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("embeddings", {})
        where = str(path.relative_to(config_dir.parent))
        _add(emb.get("model_name"), "bi-encoder", where)
        _add(emb.get("fallback_model"), "bi-encoder", where)

    rag_path = config_dir / "rag.yaml"
    if rag_path.exists():
        # Imported here so listing BERTopic models does not need the rag extra.
        from litsynth.rag.settings import RagSettings

        retrieval = RagSettings.from_yaml(rag_path).retrieval
        where = str(rag_path.relative_to(config_dir.parent))
        _add(retrieval.dense.model, "bi-encoder", where)
        _add(retrieval.dense.fallback_model, "bi-encoder", where)
        _add(retrieval.rerank.model, "cross-encoder", where)

    return [
        HFModel(name=name, kind=kind, used_by=tuple(dict.fromkeys(where)))
        for (name, kind), where in sorted(uses.items())
    ]


def is_cached(name: str) -> bool:
    """True if the model's ``config.json`` is already in the local hub cache."""
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(hub_repo_id(name), "config.json"), str)


def download(model: HFModel) -> None:
    """Fetch a model into the hub cache by loading it once with sentence-transformers.

    Loading (rather than ``snapshot_download``) fetches only the files the
    library actually reads, not every ONNX/OpenVINO export in the repository.
    """
    from huggingface_hub import constants

    if constants.HF_HUB_OFFLINE:
        raise RuntimeError(
            "HF_HUB_OFFLINE is set in this environment; unset it to download models."
        )
    from sentence_transformers import CrossEncoder, SentenceTransformer

    logger.info("Downloading %s (%s)", model.repo_id, model.kind)
    loader = CrossEncoder if model.kind == "cross-encoder" else SentenceTransformer
    loader(model.name)
