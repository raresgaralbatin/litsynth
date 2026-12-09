"""Tests for litsynth.hf_models: which models the configuration needs."""

from __future__ import annotations

from pathlib import Path

from litsynth.hf_models import configured_models, hub_repo_id


def test_hub_repo_id_expands_short_names() -> None:
    assert hub_repo_id("all-MiniLM-L6-v2") == "sentence-transformers/all-MiniLM-L6-v2"
    assert hub_repo_id("cross-encoder/ms-marco-MiniLM-L-6-v2") == (
        "cross-encoder/ms-marco-MiniLM-L-6-v2")


def test_models_collected_from_study_configs(tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    for study, model in [("a", "allenai-specter"), ("b", "allenai-specter")]:
        path = config_dir / "models" / study / "bertopic.yaml"
        path.parent.mkdir(parents=True)
        path.write_text(
            f"embeddings:\n  model_name: {model}\n  fallback_model: all-MiniLM-L6-v2\n",
            encoding="utf-8")

    models = {m.name: m for m in configured_models(config_dir)}

    assert set(models) == {"allenai-specter", "all-MiniLM-L6-v2"}   # deduplicated
    assert models["allenai-specter"].used_by == (
        "config/models/a/bertopic.yaml", "config/models/b/bertopic.yaml")
    assert {m.kind for m in models.values()} == {"bi-encoder"}


def test_real_config_includes_reranker() -> None:
    kinds = {m.name: m.kind for m in configured_models()}
    assert kinds.get("cross-encoder/ms-marco-MiniLM-L-6-v2") == "cross-encoder"
