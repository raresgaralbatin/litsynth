"""Citation check: does a record cite a work by the focal author?

A "citing papers" export from a database is not clean: it contains records
whose reference list does not actually cite the focal work. Each reference is
tested, after lower-casing and accent-stripping, against three rules; the
first that fires is recorded with the matching reference as evidence:

a. *surname* — a token in the author field (the first ``author_field_chars``
   characters of the reference) is within ``max_surname_edits`` Levenshtein
   edits of the surname. Fuzzy on purpose: the flow export alone has more than
   50 spellings of "csikszentmihalyi".
b. *swapped name* — the database parsed "Mihaly Csikszentmihalyi" as surname
   "Mihaly", initial "C." (``swapped_name_pattern``).
c. *work title* — the reference has no author and begins with one of the
   author's work titles.

A reference that mentions the surname only inside another author's title
("Barnett L., Play and intrinsic rewards: a reply to Csikszentmihalyi")
matches none of the rules and does not count.
"""

from __future__ import annotations

import re
from pathlib import Path

from litsynth.curation.config import CitationRules
from litsynth.curation.text import levenshtein, strip_accents

# Candidate surname tokens: a run of 10-22 letters (the surname is 16).
_AUTHOR_TOKEN = re.compile(r"[a-z]{10,22}")


def load_work_titles(path: Path) -> list[str]:
    """Read the focal author's work titles (one per line, '#' comments), normalised."""
    if not path.exists():
        raise FileNotFoundError(f"work-title list missing: {path}")
    titles = [re.sub(r"\s+", " ", strip_accents(line.strip()))
              for line in path.read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.startswith("#")]
    if not titles:
        raise ValueError(f"{path.name} contains no titles")
    return titles


def citation_match(refs: object, work_titles: list[str], rules: CitationRules) -> tuple[str, str]:
    """Return ``(rule, evidence)`` for the first reference citing the focal author.

    ``rule`` is "surname", "swapped_name", "work_title", or "" when nothing
    matches; rules are tried in that order over all references.

    References in a Scopus export are separated by "; ", as are the authors
    inside one reference, so splitting on "; " over-segments: a multi-author
    reference becomes one fragment per author, the last carrying the title.
    That is harmless for rules a and b (the surname token or "mihaly c." still
    heads its own fragment) and is what rule c relies on: a title-first
    fragment means the reference had no author in front of it.
    """
    if not isinstance(refs, str) or not refs.strip():
        return "", ""
    fragments = [f.strip() for f in strip_accents(refs).split("; ") if f.strip()]
    surname = rules.surname
    for frag in fragments:                                   # rule a — surname
        for tok in _AUTHOR_TOKEN.findall(frag[:rules.author_field_chars]):
            if abs(len(tok) - len(surname)) <= rules.max_surname_edits + 1 \
                    and levenshtein(tok, surname) <= rules.max_surname_edits:
                return "surname", frag[:120]
    for frag in fragments:                                   # rule b — swapped name
        if re.search(rules.swapped_name_pattern, frag[:80]):
            return "swapped_name", frag[:120]
    for frag in fragments:                                   # rule c — author-less title
        f = re.sub(r"\s+", " ", frag)
        for t in work_titles:
            if f == t or (f.startswith(t) and re.match(r"\s*[,;(]", f[len(t):])):
                return "work_title", frag[:120]
    return "", ""
