"""Tests for litsynth.methods and the method register (docs/methods/register.yaml).

The register is the machine-readable list of every method step under review. These
tests keep it consistent with the code: its version equals METHODS_VERSION (which the
run id uses), ids are unique, and every path it names exists.
"""

from __future__ import annotations

import re

import pytest
import yaml

from litsynth.methods import METHODS_VERSION
from litsynth.paths import PROJECT_ROOT

REGISTER = PROJECT_ROOT / "docs" / "methods" / "register.yaml"
INVENTORY = PROJECT_ROOT / "docs" / "methods-review" / "inventory"
STAGE_FILES = PROJECT_ROOT / "docs" / "methods-review" / "stages"
# Stage order revised by the strategy review (docs/methods-review/strategy/README.md):
# S0b and SC are new, S12 split into S12a (interfaces) and S12b (release).
# SU (dependency upgrade) and SB (blueprint) were added on 2026-12-24.
STAGES = {"S0", "S0b", "SB", "S1", "SU", "S2a", "S2b", "S3", "SC", "S4", "S5", "S6", "S7", "S8", "S9",
          "S10", "S11", "S12a", "S12b"}
STATUSES = {"inventoried", "carded", "pre-registered", "decided"}
DECISIONS = {None, "keep", "change-default", "replace", "option", "remove"}

pytestmark = pytest.mark.skipif(not REGISTER.exists(), reason="register not in this checkout")


@pytest.fixture(scope="module")
def register() -> dict:
    return yaml.safe_load(REGISTER.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def entries(register: dict) -> list[dict]:
    defaults = register.get("defaults", {})
    return [{**defaults, **m} for m in register["methods"]]


def test_register_version_matches_code(register: dict) -> None:
    """The run id appends METHODS_VERSION; the register must say which version it is."""
    assert register["version"] == METHODS_VERSION


def test_ids_unique_and_well_formed(entries: list[dict]) -> None:
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids)), "duplicate register ids"
    for i in ids:
        assert re.fullmatch(r"[a-z_]+\.[a-z_]+", i), f"malformed id {i!r}"


def test_fields_take_allowed_values(entries: list[dict]) -> None:
    for e in entries:
        assert e["stage"] in STAGES, e["id"]
        assert e["status"] in STATUSES, e["id"]
        assert e["decision"] in DECISIONS, e["id"]
        assert e["name"].strip(), e["id"]
        if e["decision"] is not None:
            assert e["status"] == "decided", f"{e['id']}: decision without status 'decided'"
        if e["card"] is not None:
            assert (PROJECT_ROOT / e["card"]).is_file(), f"{e['id']}: missing card {e['card']}"


def test_every_stage_has_a_stage_file(entries: list[dict]) -> None:
    """A register entry's stage must name a ledger file, so a renamed stage leaves no orphans."""
    missing = sorted({e["stage"] for e in entries if not (STAGE_FILES / f"{e['stage']}.md").is_file()})
    assert missing == []


def test_named_paths_exist(entries: list[dict]) -> None:
    missing = [
        (e["id"], p)
        for e in entries
        for p in [*e.get("code", []), *e.get("config", [])]
        if not (PROJECT_ROOT / p).exists()
    ]
    assert missing == []


def test_existing_steps_point_to_inventory(entries: list[dict]) -> None:
    """Every step that exists today has evidence on file; steps the review adds do not."""
    for e in entries:
        if e["new"]:
            assert "inventory" not in e, e["id"]
            continue
        file_part = e["inventory"].split("#")[0]
        assert (INVENTORY / file_part).is_file(), f"{e['id']}: {e['inventory']}"
