"""Check whether a methods-review stage meets its gate, as far as a script can tell.

The gate is defined in docs/methods-review/README.md. This script checks the parts that
leave a trace in files and in the git history; a person or a review agent judges the rest.

Method
------
For each stage it reads the stage file, the method register and the experiment folders.

1. Sections. Pre-registration, Evidence, Decisions, Adversarial review and Sign-off exist,
   and every section of the file holds text besides the template comment. "None" plus a
   reason is text. The sign-off names a date. Every row of the tables "Taken as given today"
   and "Search and candidates" has its last column filled in.
2. Register. Every method of the stage is decided, says whether results change, and has a
   card file.
3. Experiments. A stage owns the folders ``data/experiments/<stage>_<name>/``. Each has a
   ``manifest.json`` with ``started_at`` (ISO 8601 with a time zone), is named in the
   Evidence section, and was named in a Pre-registration section committed before it
   started. That commit touches files under docs/ only.

Commit times are committer dates, so the order survives a merge commit but not a squash.
``data/`` is not versioned: without the experiment folders, step 3 is skipped with a note.

Not checked: the quality of decisions and cards, test tiers, citations, before/after
reports, and ``pytest`` and ``ruff``, which CI runs.

Usage
-----
    python scripts/review/check_stage.py S1

Exit code 0 if every check passes, 1 if not.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from litsynth.paths import PROJECT_ROOT

STAGE_DIR = Path("docs/methods-review/stages")
REGISTER = Path("docs/methods/register.yaml")
EXPERIMENT_DIR = Path("data/experiments")

PREREGISTRATION = "Pre-registration"
EVIDENCE = "Evidence"
SIGN_OFF = "Sign-off"
GIVENS = "Taken as given today"
CANDIDATES = "Search and candidates"
REQUIRED_SECTIONS = (PREREGISTRATION, EVIDENCE, "Decisions", "Adversarial review", SIGN_OFF)


@dataclass
class GateReport:
    """What the gate check found for one stage."""

    stage: str
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SectionVersion:
    """The Pre-registration section as one commit left it."""

    commit: str
    committed_at: datetime
    text: str


def read_sections(markdown: str) -> dict[str, str]:
    """Map each level-2 heading to its text, without HTML comments (the template hints)."""
    without_comments = re.sub(r"<!--.*?-->", "", markdown, flags=re.DOTALL)
    parts = re.split(r"^## +(.+?) *$", without_comments, flags=re.MULTILINE)
    return {heading: body.strip() for heading, body in zip(parts[1::2], parts[2::2], strict=True)}


def is_marked_done(markdown: str) -> bool:
    """Whether the stage file's status line says the stage is done."""
    return re.search(r"^Status: done\b", markdown, flags=re.MULTILINE) is not None


def names_experiment(text: str, experiment: str) -> bool:
    """Whether the text names this experiment id, not merely a longer id that contains it."""
    return re.search(rf"(?<![\w-]){re.escape(experiment)}(?![\w-])", text) is not None


def check_sections(sections: dict[str, str]) -> list[str]:
    """Required sections exist, no section is blank, and the sign-off is dated."""
    failures = [f"section '{s}' is missing" for s in REQUIRED_SECTIONS if s not in sections]
    failures += [f"section '{s}' is blank" for s, text in sections.items() if not text]
    if sections.get(SIGN_OFF) and not re.search(r"\b\d{4}-\d{2}-\d{2}\b", sections[SIGN_OFF]):
        failures.append(f"section '{SIGN_OFF}' names no date (YYYY-MM-DD)")
    return failures


def unanswered_rows(text: str) -> list[str]:
    """First two cells of every table row whose last cell is blank; header lines are never blank."""
    rows = [
        [cell.strip() for cell in line.strip().removeprefix("|").removesuffix("|").split("|")]
        for line in text.splitlines()
        if line.lstrip().startswith("|")
    ]
    return [": ".join(row[:2]) for row in rows if not row[-1]]


def check_answers(sections: dict[str, str]) -> list[str]:
    """Every given has an answer and every candidate an outcome."""
    failures = [f"given without answer: {r}" for r in unanswered_rows(sections.get(GIVENS, ""))]
    candidates = unanswered_rows(sections.get(CANDIDATES, ""))
    return failures + [f"candidate without outcome: {r}" for r in candidates]


def check_register(root: Path, stage: str) -> list[str]:
    """Every method of the stage is decided, says whether results change, and has a card."""
    register = yaml.safe_load((root / REGISTER).read_text(encoding="utf-8"))
    failures = []
    for entry in ({**register["defaults"], **m} for m in register["methods"]):
        if entry["stage"] != stage:
            continue
        missing = []
        if entry["status"] != "decided" or entry["decision"] is None:
            missing.append("no decision")
        if entry["results_change"] is None:
            missing.append("results_change not set")
        if entry["card"] is None or not (root / entry["card"]).is_file():
            missing.append("no card")
        if missing:
            failures.append(f"method {entry['id']}: {', '.join(missing)}")
    return failures


def _git(root: Path, *args: str) -> str:
    """Output of a git command; raises if git fails."""
    result = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    )
    return result.stdout


def preregistration_history(root: Path, stage_file: Path) -> list[SectionVersion]:
    """The Pre-registration section after each commit that wrote the stage file, oldest first."""
    log = _git(
        root, "log", "--reverse", "--diff-filter=AM", "--format=%H %cI", "--", stage_file.as_posix()
    )
    history = []
    for line in log.splitlines():
        commit, date = line.split(" ", 1)
        text = _git(root, "show", f"{commit}:{stage_file.as_posix()}")
        section = read_sections(text).get(PREREGISTRATION, "")
        history.append(SectionVersion(commit, datetime.fromisoformat(date), section))
    return history


def read_start(manifest: Path) -> datetime:
    """The experiment's start time; raises ValueError with the reason if it is unusable."""
    if not manifest.is_file():
        raise ValueError("no manifest.json")
    started = json.loads(manifest.read_text(encoding="utf-8")).get("started_at")
    if started is None:
        raise ValueError("manifest.json has no started_at")
    start = datetime.fromisoformat(started)
    if start.tzinfo is None:
        raise ValueError(f"started_at {started!r} has no time zone")
    return start


def check_experiments(root: Path, stage: str, sections: dict[str, str]) -> list[str]:
    """Each experiment is in the evidence and was pre-registered, on its own, before it ran."""
    folders = sorted(p for p in (root / EXPERIMENT_DIR).glob(f"{stage}_*") if p.is_dir())
    on_disk = {p.name for p in folders}
    evidence = sections.get(EVIDENCE, "")
    cited = set(re.findall(rf"(?<![\w-]){re.escape(stage)}_[\w-]+", evidence))
    failures = [f"experiment {e}: in Evidence, but not on disk" for e in sorted(cited - on_disk)]
    if not folders:
        return failures

    history = preregistration_history(root, STAGE_DIR / f"{stage}.md")
    for folder in folders:
        name = folder.name
        if name not in cited:
            failures.append(f"experiment {name}: not named in Evidence")
        try:
            start = read_start(folder / "manifest.json")
        except ValueError as error:
            failures.append(f"experiment {name}: {error}")
            continue
        registered = next((v for v in history if names_experiment(v.text, name)), None)
        if registered is None:
            failures.append(f"experiment {name}: not named in any committed pre-registration")
            continue
        if registered.committed_at >= start:
            failures.append(
                f"experiment {name}: started {start.isoformat()}, before its pre-registration "
                f"was committed ({registered.commit[:7]}, {registered.committed_at.isoformat()})"
            )
        changed = _git(root, "show", "--name-only", "--format=", registered.commit).split("\n")
        other = sorted(f for f in changed if f and not f.startswith("docs/"))
        if other:
            failures.append(
                f"experiment {name}: pre-registration commit {registered.commit[:7]} also "
                f"changes {', '.join(other)}"
            )
    return failures


def check_stage(root: Path, stage: str) -> GateReport:
    """Run every check for one stage; raises FileNotFoundError if it has no stage file."""
    sections = read_sections((root / STAGE_DIR / f"{stage}.md").read_text(encoding="utf-8"))
    report = GateReport(
        stage, check_sections(sections) + check_answers(sections) + check_register(root, stage)
    )
    if (root / EXPERIMENT_DIR).is_dir():
        report.failures += check_experiments(root, stage, sections)
    else:
        report.notes.append(f"{EXPERIMENT_DIR}/ is not on this machine: experiments not checked")
    return report


def main(argv: list[str] | None = None) -> int:
    """Print the gate report of each stage named on the command line."""
    parser = argparse.ArgumentParser(description="Check the gate of a methods-review stage.")
    parser.add_argument("stages", nargs="+", metavar="STAGE", help="stage id, e.g. S1")
    args = parser.parse_args(argv)
    failed = False
    for stage in args.stages:
        if not (PROJECT_ROOT / STAGE_DIR / f"{stage}.md").is_file():
            parser.error(f"no stage file {STAGE_DIR / f'{stage}.md'}")
        report = check_stage(PROJECT_ROOT, stage)
        failed = failed or bool(report.failures)
        print(f"{stage}: {len(report.failures)} open" if report.failures else f"{stage}: pass")
        for line in report.failures:
            print(f"  - {line}")
        for line in report.notes:
            print(f"  note: {line}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
