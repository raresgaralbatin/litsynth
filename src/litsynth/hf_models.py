"""Hugging Face models the pipeline needs: list them, check the cache, download them.

Fetch the models once, explicitly, with ``litsynth models download``. The Q&A part and
the dashboard set ``HF_HUB_OFFLINE=1`` (see ``litsynth._fork_safety``), so they never
download. The BERTopic stage does not: with a network connection it fetches a missing
model, at its pinned commit.

The list is read from configuration, not hard-coded, so a model swapped in a
YAML file is picked up here automatically:

- ``config/models/<study>/bertopic.yaml``: ``embeddings.model_name`` and
  ``embeddings.fallback_model`` (bi-encoders; only the first embeds the corpus).
- ``config/rag.yaml``: ``retrieval.dense.model`` / ``fallback_model`` (query
  encoder) and ``retrieval.rerank.model`` (cross-encoder reranker).

Each model is pinned to a hub commit in ``config/hf_models.yaml``, so a download, a
cache check and every load in the package use the same weights however the repository
changes later (pins added 2026-12-10, methods review S0). Six scripts under ``scripts/``
still load models without the pin; stage S3 ports them.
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


def pinned_revisions(config_dir: Path = CONFIG_DIR) -> dict[str, str]:
    """Hub id → pinned commit id, read from ``<config_dir>/hf_models.yaml``.

    Returns an empty mapping when the file does not exist. A malformed entry raises
    (fail loudly): a revision must be a 40-character hexadecimal commit id, because
    a branch or tag name would move and defeat the pin.
    """
    path = config_dir / "hf_models.yaml"
    if not path.exists():
        return {}
    raw = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("revisions") or {}
    pins: dict[str, str] = {}
    for repo, revision in raw.items():
        rev = str(revision)
        if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
            raise ValueError(
                f"{path}: revision for {repo!r} must be a 40-character commit id, got {rev!r}")
        pins[hub_repo_id(str(repo))] = rev
    return pins


def revision_for(name: str, config_dir: Path = CONFIG_DIR) -> str | None:
    """Pinned commit of a model given by short name or hub id; None if not pinned."""
    return pinned_revisions(config_dir).get(hub_repo_id(name))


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


def is_cached(name: str, config_dir: Path = CONFIG_DIR) -> bool:
    """True if the model's ``config.json`` at its pinned commit is in the local hub cache.

    An unpinned model is looked up at the cache's ``main`` reference.
    """
    from huggingface_hub import try_to_load_from_cache

    return isinstance(
        try_to_load_from_cache(
            hub_repo_id(name), "config.json", revision=revision_for(name, config_dir)),
        str,
    )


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

    revision = revision_for(model.name)
    logger.info("Downloading %s (%s) at revision %s", model.repo_id, model.kind,
                revision or "main (not pinned)")
    loader = CrossEncoder if model.kind == "cross-encoder" else SentenceTransformer
    loader(model.name, revision=revision)
