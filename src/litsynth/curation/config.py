"""Curation parameters, read from ``config/curation/<study>.yaml``."""

from __future__ import annotations

import glob
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from litsynth.paths import CONFIG_DIR, PROJECT_ROOT, resolve


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AbstractRules(_Frozen):
    """When a record counts as having an abstract, and where lost ones were recovered."""

    # Strings a database writes INTO the abstract field to signal "no abstract".
    sentinels: tuple[str, ...]
    # Any abstract shorter than this is not an abstract.
    min_chars: int
    # Hand-verified look-up of placeholder records (EID, status, abstract, abstract_source).
    recovery_table: Path | None = None
    # Only recovery rows whose status starts with this are put back into the corpus.
    recovered_status_prefix: str = "RECOVERED"

    @field_validator("recovery_table", mode="after")
    @classmethod
    def _anchor(cls, value: Path | None) -> Path | None:
        return resolve(value) if value is not None else None


class CitationRules(_Frozen):
    """Does a reference cite the focal author? (see ``litsynth.curation.citations``)."""

    surname: str
    # Levenshtein edits allowed between an author-field token and ``surname``.
    max_surname_edits: int
    # The surname must appear within this many characters of a reference's start.
    author_field_chars: int
    # Regex for the database parsing "Firstname Surname" as surname "Firstname".
    swapped_name_pattern: str
    # Titles of the author's works, for references exported without an author.
    work_titles: Path

    @field_validator("work_titles", mode="after")
    @classmethod
    def _anchor(cls, value: Path) -> Path:
        return resolve(value)


class JournalLists(_Frozen):
    """Journal rankings whose union is the allowlist (see ``litsynth.curation.journals``)."""

    ft50_xlsx: Path
    vhb_csv: Path
    scopus_q1_csv: Path

    @field_validator("*", mode="after")
    @classmethod
    def _anchor(cls, value: Path) -> Path:
        return resolve(value)


class DuplicateRules(_Frozen):
    """When two records are the same article (see ``litsynth.curation.duplicates``)."""

    # Publication years may differ by this much (online-first vs print, reprints).
    year_tolerance: int
    # difflib sequence-similarity ratio at or above which two title keys match.
    title_similarity: float


class CurationConfig(_Frozen):
    """Everything one study's curation reads, writes and decides by."""

    version: str
    # Raw export: a path or a glob that must match exactly one file.
    input: str
    output: Path
    work_dir: Path
    abstracts: AbstractRules
    duplicates: DuplicateRules
    citation: CitationRules | None = None
    journals: JournalLists | None = None
    # Earlier curated corpora that a run must never overwrite.
    frozen_outputs: tuple[Path, ...] = ()

    @field_validator("output", "work_dir", mode="after")
    @classmethod
    def _anchor(cls, value: Path) -> Path:
        return resolve(value)

    @field_validator("frozen_outputs", mode="after")
    @classmethod
    def _anchor_all(cls, value: tuple[Path, ...]) -> tuple[Path, ...]:
        return tuple(resolve(p) for p in value)

    def input_file(self) -> Path:
        """The single raw export ``input`` names; fails if it matches none or several."""
        matches = sorted(glob.glob(str(PROJECT_ROOT / self.input)))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"expected exactly one file for {self.input!r}, found {len(matches)}")
        return Path(matches[0])


def load_curation_config(study: str | Path) -> CurationConfig:
    """Load ``config/curation/<study>.yaml``, or a YAML file given by path."""
    path = Path(study) if str(study).endswith((".yaml", ".yml")) else (
        CONFIG_DIR / "curation" / f"{study}.yaml")
    raw = yaml.safe_load(resolve(path).read_text(encoding="utf-8"))
    return CurationConfig.model_validate(raw)
