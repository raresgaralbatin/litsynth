"""Placeholder abstracts: detect them, and put back the ones recovered by hand.

Scopus writes the literal string ``[No abstract available]`` where an
abstract is missing. That string is non-empty, so a naive "has an abstract"
test lets such records through, where they become topic-model outliers.
"""

from __future__ import annotations

import pandas as pd

from litsynth.curation.config import AbstractRules


def has_real_abstract(abstract: object, rules: AbstractRules) -> bool:
    """False for a missing, placeholder, or implausibly short abstract."""
    if not isinstance(abstract, str):
        return False
    text = abstract.strip()
    if not text or text in rules.sentinels:
        return False
    return len(text) >= rules.min_chars


def load_abstract_recovery(rules: AbstractRules) -> pd.DataFrame:
    """Read the hand-verified recovery table, indexed by Scopus EID.

    Every placeholder record has one row. Columns used: ``status``
    (rows starting with ``rules.recovered_status_prefix`` are put back;
    anything else stays dropped), ``abstract`` (the recovered text) and
    ``abstract_source`` (where it came from). Fails loudly on a malformed
    file rather than silently recovering nothing.
    """
    path = rules.recovery_table
    if path is None:
        raise ValueError("no recovery_table configured")
    if not path.exists():
        raise FileNotFoundError(f"abstract recovery table missing: {path}")
    rec = pd.read_csv(path, dtype=str).fillna("")
    for col in ("EID", "status", "abstract", "abstract_source"):
        if col not in rec.columns:
            raise ValueError(f"{path.name} lacks required column {col!r}")
    if rec["EID"].duplicated().any():
        raise ValueError(f"{path.name} has duplicate EIDs")
    recovered = rec["status"].str.startswith(rules.recovered_status_prefix)
    bad = rec[recovered & ~rec["abstract"].apply(has_real_abstract, rules=rules)]
    if len(bad):
        raise ValueError(
            f"{path.name}: {len(bad)} RECOVERED row(s) have no usable abstract text: "
            + ", ".join(bad["EID"])
        )
    return rec.set_index("EID")
