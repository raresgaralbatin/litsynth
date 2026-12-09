"""String normalisation shared by the curation steps."""

from __future__ import annotations

import re
import unicodedata

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_OFFICIAL_PUB = re.compile(
    r"\s*(?::|,)?\s*official (?:publication|journal) of\b.*$", re.IGNORECASE)


def normalize_title(s: object) -> str:
    """Lowercase, '&' → 'and', drop a leading 'the', collapse non-alphanumerics to spaces."""
    if not isinstance(s, str):
        return ""
    s = s.lower().strip()
    s = re.sub(r"\s*&\s*", " and ", s)
    s = re.sub(r"^the\s+", "", s)
    s = _NON_ALNUM.sub(" ", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def normalize_source_title(s: object) -> str:
    """``normalize_title`` plus one Scopus quirk: a trailing "official publication of …"."""
    if not isinstance(s, str):
        return ""
    return normalize_title(_OFFICIAL_PUB.sub("", s))


def strip_accents(s: str) -> str:
    """Lower-case and drop diacritics (Csíkszentmihályi → csikszentmihalyi)."""
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def levenshtein(a: str, b: str) -> int:
    """Plain edit distance (insert / delete / substitute, unit cost)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def first_author_surname(authors: object) -> str:
    """'Brown S.P.; Cron W.L.' -> 'brown'. Scopus lists 'Surname Initials'."""
    if not isinstance(authors, str) or not authors.strip():
        return ""
    first = authors.split(";")[0].strip()
    return _NON_ALNUM.sub("", first.split(" ")[0].lower())
