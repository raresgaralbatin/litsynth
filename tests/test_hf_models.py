"""Tests for litsynth.hf_models: which models the configuration needs."""

from __future__ import annotations

from pathlib import Path

import pytest

from litsynth.hf_models import configured_models, hub_repo_id, pinned_revisions, revision_for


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


# ---- revision pins (config/hf_models.yaml, methods review S0) ----------------

_SHA_A = "a" * 40
_SHA_B = "0123456789abcdef0123456789abcdef01234567"


def _write_pins(config_dir: Path, body: str) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "hf_models.yaml").write_text(body, encoding="utf-8")


def test_every_configured_model_is_pinned() -> None:
    """A model used by a run or by RAG must load a fixed commit, never a moving branch."""
    unpinned = [m.name for m in configured_models() if revision_for(m.name) is None]
    assert unpinned == []


def test_reported_embedding_pin_matches_run_id_constant() -> None:
    """The pinned SPECTER commit is the one the reported run ids assume.

    If the pin moved, the digest would append an embedding_revision part and the
    reported ids 65fb1dd7b268 / f8c3cb7fbe18 would no longer reproduce.
    """
    from litsynth.ingestion.base import _REPORTED_RUNS_EMBEDDING

    repo, sha = _REPORTED_RUNS_EMBEDDING
    assert revision_for(repo) == sha
    assert revision_for("allenai-specter") == sha        # short name resolves the same


def test_revision_for_expands_short_names(tmp_path: Path) -> None:
    _write_pins(tmp_path, f"revisions:\n  sentence-transformers/demo-model: {_SHA_B}\n")
    assert revision_for("demo-model", tmp_path) == _SHA_B
    assert revision_for("sentence-transformers/demo-model", tmp_path) == _SHA_B
    assert revision_for("other-model", tmp_path) is None


def test_missing_pins_file_means_no_pins(tmp_path: Path) -> None:
    assert pinned_revisions(tmp_path) == {}


@pytest.mark.parametrize("bad", ["main", "v1.0", "a" * 39, "A" * 40, "g" * 40])
def test_pin_must_be_a_full_commit_id(tmp_path: Path, bad: str) -> None:
    """Branch or tag names move, so they are rejected loudly."""
    _write_pins(tmp_path, f"revisions:\n  org/model: '{bad}'\n")
    with pytest.raises(ValueError, match="40-character commit id"):
        pinned_revisions(tmp_path)


def test_valid_pin_accepted(tmp_path: Path) -> None:
    _write_pins(tmp_path, f"revisions:\n  org/model: {_SHA_A}\n")
    assert pinned_revisions(tmp_path) == {"org/model": _SHA_A}
