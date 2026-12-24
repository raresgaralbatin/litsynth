"""Tests for the stage gate (scripts/review/check_stage.py).

The rules are checked on a small git repository whose commit dates are set by hand, so
the order of pre-registration and experiment is known. The last test applies the gate to
this repository: a stage file that says "Status: done" must pass, in CI too.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from litsynth.paths import PROJECT_ROOT

SCRIPT = PROJECT_ROOT / "scripts" / "review" / "check_stage.py"
STAGE_DIR = PROJECT_ROOT / "docs" / "methods-review" / "stages"

pytestmark = pytest.mark.skipif(
    not SCRIPT.is_file() or not STAGE_DIR.is_dir(), reason="scripts or ledger not in this checkout"
)
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")

SECTIONS = {
    "Pre-registration": "Experiment S1_dedup. Primary endpoint: F1.",
    "Evidence": "S1_dedup: F1 0.95.",
    "Decisions": "Keep the current rule.",
    "Adversarial review": "No objection left open.",
    "Sign-off": "2027-01-05, all decisions.",
}
REGISTERED = "2027-01-01T10:00:00+00:00"
LATER = "2027-01-03T10:00:00+00:00"


@pytest.fixture(scope="module")
def gate():
    spec = importlib.util.spec_from_file_location("check_stage", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def _write_stage(root: Path, sections: dict[str, str]) -> None:
    body = "\n\n".join(f"## {h}\n<!-- template hint -->\n{t}" for h, t in sections.items())
    path = root / "docs/methods-review/stages/S1.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# S1\n\nStatus: done.\n\n{body}\n", encoding="utf-8")


def _write_register(root: Path, **changes: object) -> None:
    entry = {"id": "curation.dedup", "stage": "S1", "status": "decided", "decision": "keep",
             "results_change": False, "card": "docs/methods/curation.dedup.md", **changes}
    defaults = {"status": "inventoried", "decision": None, "results_change": None, "card": None}
    path = root / "docs/methods/register.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"defaults": defaults, "methods": [entry]}), encoding="utf-8")
    (path.parent / "curation.dedup.md").write_text("# Card\n", encoding="utf-8")


def _write_experiment(root: Path, started_at: str | None, name: str = "S1_dedup") -> None:
    folder = root / "data/experiments" / name
    folder.mkdir(parents=True)
    if started_at is not None:
        (folder / "manifest.json").write_text(json.dumps({"started_at": started_at}))


def _commit(root: Path, date: str) -> None:
    env = {**os.environ, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.org",
                "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    subprocess.run(["git", "-C", str(root), "add", "docs", "src"], check=True, env=env)
    subprocess.run(["git", "-C", str(root), *identity, "commit", "-qm", "x"], check=True, env=env)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A finished stage S1: blank ledger, then the pre-registration, then the results."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "src").mkdir()
    (tmp_path / "src/code.py").write_text("x = 1\n")
    _write_register(tmp_path)
    _write_stage(tmp_path, dict.fromkeys(SECTIONS, ""))
    _commit(tmp_path, "2026-12-31T10:00:00+00:00")
    _write_stage(
        tmp_path,
        {**dict.fromkeys(SECTIONS, ""), "Pre-registration": SECTIONS["Pre-registration"]},
    )
    _commit(tmp_path, REGISTERED)
    _write_stage(tmp_path, SECTIONS)
    _commit(tmp_path, "2027-01-05T10:00:00+00:00")
    return tmp_path


@needs_git
def test_finished_stage_passes(gate, repo: Path) -> None:
    _write_experiment(repo, LATER)
    assert gate.check_stage(repo, "S1").failures == []


@needs_git
@pytest.mark.parametrize("section", SECTIONS)
def test_blank_or_missing_section_fails(gate, repo: Path, section: str) -> None:
    """A section that holds only the template comment counts as blank."""
    _write_stage(repo, {**SECTIONS, section: ""})
    assert f"section '{section}' is blank" in gate.check_stage(repo, "S1").failures
    _write_stage(repo, {h: t for h, t in SECTIONS.items() if h != section})
    assert f"section '{section}' is missing" in gate.check_stage(repo, "S1").failures


def test_sign_off_needs_a_date(gate) -> None:
    failures = gate.check_sections({**SECTIONS, "Sign-off": "Signed off."})
    assert failures == ["section 'Sign-off' names no date (YYYY-MM-DD)"]


def test_every_given_needs_an_answer(gate) -> None:
    table = (
        "Some introduction.\n\n"
        "| # | Given | Look at instead | Answer |\n|---|---|---|---|\n"
        "| G1 | One word list | None at all | Replaced, see Decisions |\n"
        "| G2 | Nouns only | All words | |\n"
    )
    assert gate.check_answers({gate.GIVENS: table}) == ["given without answer: G2: Nouns only"]
    assert gate.check_answers(SECTIONS) == []


def test_every_candidate_needs_an_outcome(gate) -> None:
    """The section may hold two tables, the search log and the candidates; both are read."""
    text = (
        "| Round | Place | New |\n|---|---|---|\n| 1 | OpenAlex | 2 |\n\n"
        "| Candidate | Source | Kind | Outcome |\n|---|---|---|---|\n"
        "| Method A | L601 | Clustering | Left after round 1 |\n"
        "| Method B | L614 | Neural | |\n"
    )
    assert gate.check_answers({gate.CANDIDATES: text}) == [
        "candidate without outcome: Method B: L614"
    ]


def test_every_open_stage_lists_what_it_takes_as_given(gate) -> None:
    """Each stage that explores also questions its own starting points (README, "Nothing is given")."""
    for path in sorted(STAGE_DIR.glob("*.md")):
        sections = gate.read_sections(path.read_text(encoding="utf-8"))
        if "Ideas and exploration" in sections:
            assert "| G1 |" in sections.get(gate.GIVENS, ""), path.name
            assert path.stem == "SB" or gate.CANDIDATES in sections, path.name


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, []),
        ({"stage": "S4", "decision": None}, []),
        ({"status": "carded", "decision": None}, ["method curation.dedup: no decision"]),
        ({"results_change": None}, ["method curation.dedup: results_change not set"]),
        ({"card": "docs/methods/absent.md"}, ["method curation.dedup: no card"]),
    ],
)
def test_register_entries_must_be_complete(
    gate, tmp_path: Path, changes: dict, expected: list[str]
) -> None:
    _write_register(tmp_path, **changes)
    assert gate.check_register(tmp_path, "S1") == expected


@needs_git
@pytest.mark.parametrize("started_at", ["2027-01-01T09:59:59+00:00", "2027-01-01T11:30:00+02:00"])
def test_experiment_before_its_preregistration_fails(gate, repo: Path, started_at: str) -> None:
    """The second start is 09:30 UTC: later on the clock face, earlier in time."""
    _write_experiment(repo, started_at)
    (failure,) = gate.check_stage(repo, "S1").failures
    assert "before its pre-registration was committed" in failure


@needs_git
def test_experiment_registered_only_after_it_ran_fails(gate, repo: Path) -> None:
    """An earlier pre-registration of another experiment does not cover a new one."""
    _write_experiment(repo, LATER)
    _write_experiment(repo, LATER, name="S1_dedup-late")
    _write_stage(repo, {h: t + " S1_dedup-late." for h, t in SECTIONS.items()})
    _commit(repo, "2027-01-06T10:00:00+00:00")
    (failure,) = gate.check_stage(repo, "S1").failures
    assert failure.startswith("experiment S1_dedup-late: started")


@needs_git
def test_preregistration_needs_its_own_commit(gate, repo: Path) -> None:
    _write_experiment(repo, "2027-01-08T10:00:00+00:00", name="S1_second")
    _write_stage(repo, {h: t + " S1_second." for h, t in SECTIONS.items()})
    (repo / "src/code.py").write_text("x = 2\n")
    _commit(repo, "2027-01-07T10:00:00+00:00")
    _write_experiment(repo, LATER)
    (failure,) = gate.check_stage(repo, "S1").failures
    assert "also changes src/code.py" in failure


@needs_git
@pytest.mark.parametrize(
    ("started_at", "reason"),
    [
        (None, "no manifest.json"),
        ("2027-01-03T10:00:00", "started_at '2027-01-03T10:00:00' has no time zone"),
    ],
)
def test_unusable_manifest_fails(gate, repo: Path, started_at: str | None, reason: str) -> None:
    _write_experiment(repo, started_at)
    assert gate.check_stage(repo, "S1").failures == [f"experiment S1_dedup: {reason}"]


@needs_git
def test_evidence_and_experiment_folders_must_agree(gate, repo: Path) -> None:
    _write_experiment(repo, LATER, name="S1_unreported")
    failures = gate.check_stage(repo, "S1").failures
    assert "experiment S1_dedup: in Evidence, but not on disk" in failures
    assert "experiment S1_unreported: not named in Evidence" in failures


@needs_git
def test_missing_experiment_data_is_noted_not_hidden(gate, repo: Path) -> None:
    """data/ is not versioned, so CI cannot check the order; the report has to say so."""
    report = gate.check_stage(repo, "S1")
    assert report.failures == []
    assert len(report.notes) == 1 and "experiments not checked" in report.notes[0]


def test_stages_marked_done_pass_the_gate(gate) -> None:
    done = [
        p.stem
        for p in sorted(STAGE_DIR.glob("*.md"))
        if p.stem != "S0" and gate.is_marked_done(p.read_text(encoding="utf-8"))
    ]
    failures = {stage: gate.check_stage(PROJECT_ROOT, stage).failures for stage in done}
    assert {stage: found for stage, found in failures.items() if found} == {}


@pytest.mark.xfail(strict=True, reason="S0: sign-off and two methods still open")
def test_s0_passes_the_gate(gate) -> None:
    """S0 set up the ledger before this gate existed; strict, so the mark goes once it passes."""
    assert gate.check_stage(PROJECT_ROOT, "S0").failures == []
