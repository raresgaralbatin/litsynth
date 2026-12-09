"""BibTeX export for retrieved papers.

Produces a string that Zotero / Mendeley / a plain `.bib` file accept. Used by
the CLI `--bibtex out.bib` flag, by the Jupyter widget's "Download BibTeX"
button, and by the Streamlit Q&A page's download link.

Format choices:
  - One entry per retrieved paper.
  - Cite key = first-author last name + year + first-noun of the title
    (deduplicated by sequence suffix on collision).
  - DOI exported as a separate field when available — Zotero auto-fetches
    metadata from the DOI which is more reliable than what we have on disk.
  - Author list joined with " and " (BibTeX convention).
  - Title and abstract LaTeX-escaped so curly-brace-loving venues
    (Wiley journals, Springer, etc.) survive a round-trip.
"""

from __future__ import annotations

import re
import unicodedata

from litsynth.rag.retriever import RetrievedPaper

_LATEX_ESCAPE = {
    # Backslash must be in the table — without it, any backslash in author
    # names, title, or abstract reaches the .bib parser as a LaTeX escape
    # character. A title containing "\input{/etc/passwd}" would otherwise
    # become an active LaTeX command when the .bib is compiled.
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def _escape(text: str) -> str:
    """Minimal LaTeX-safe escape — covers the characters that break .bib parsers.

    Iterates the input once per character, so the order of keys in
    _LATEX_ESCAPE is irrelevant: a backslash maps to "\\textbackslash{}"
    and the replacement is NOT re-scanned, so the inserted backslash
    doesn't get double-escaped.
    """
    return "".join(_LATEX_ESCAPE.get(c, c) for c in text)


def _clean_str(value) -> str | None:
    """Return ``value`` as a proper non-empty string, else None.

    Defensive against pandas NaN values that can leak through when the
    Paper schema is constructed from a parquet row with a missing string
    cell — pandas reads those as ``float('nan')`` and Pydantic v2's
    ``str | None`` doesn't always catch them depending on how the dict
    was built. Treats the literal lowercase string "nan" the same way
    for safety.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    s = value.strip()
    if not s or s.lower() == "nan":
        return None
    return s


def _ascii_fold(text: str) -> str:
    """Unicode → ASCII fold for cite keys.

    NFKD decomposes accented letters into base + combining mark
    ("Müller" → "Müller"); we then drop the combining marks. The
    result is what most BibTeX styles produce by hand: "muller", not
    "mller". Without this step, the regex strip in _cite_key would
    delete the base letter along with the diacritic.
    """
    return "".join(
        c for c in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(c)
    )


def _slug(text: str) -> str:
    """First-noun slug for the cite key — lowercase alnum first word."""
    folded = _ascii_fold(text)
    for tok in re.findall(r"[A-Za-z]+", folded):
        if len(tok) >= 3:
            return tok.lower()
    return "paper"


def _cite_key(paper, existing: set[str]) -> str:
    """Deterministic cite key: author year noun — deduped with letter suffix."""
    surname = "anon"
    if paper.authors:
        first = paper.authors[0]
        # "Surname, F." or "Smith, J.B." → "smith"; "John Smith" → "smith"
        if "," in first:
            surname = first.split(",", 1)[0].strip().split()[0]
        else:
            surname = first.strip().split()[-1]
        # ASCII-fold FIRST so "Müller" → "muller" (not "mller"); only
        # then strip non-letters.
        surname = re.sub(r"[^A-Za-z]", "", _ascii_fold(surname)).lower() or "anon"
    year = str(paper.year) if paper.year else "ND"
    noun = _slug(paper.title or "paper")
    base = f"{surname}{year}{noun}"
    if base not in existing:
        existing.add(base)
        return base
    # Collision — append a, b, c, ...
    for c in "abcdefghijklmnop":
        candidate = base + c
        if candidate not in existing:
            existing.add(candidate)
            return candidate
    # Fallback (only on >16 collisions for the same surname+year+noun)
    existing.add(base + "x")
    return base + "x"


def to_bibtex(papers: list[RetrievedPaper], *, header: str | None = None) -> str:
    """Render the retrieved papers as a single BibTeX-formatted string.

    The returned text starts with an optional comment block (``header``) — by
    default this records the query / filters / retrieval timestamp so the
    bibliography is auditable. Each paper is emitted as an ``@article``
    entry; venue info isn't always present in the corpus, so journal is
    omitted when unknown rather than fabricated.
    """
    lines: list[str] = []
    if header:
        for line in header.splitlines():
            lines.append(f"% {line}")
        lines.append("")

    seen: set[str] = set()
    for rp in papers:
        p = rp.paper
        key = _cite_key(p, seen)
        # _clean_str defends against pandas NaN values that may leak through
        # when Paper is constructed from a parquet row (NaN -> float, not str).
        title = _clean_str(p.title)
        doi = _clean_str(p.doi)
        authors = [a for a in (_clean_str(a) for a in p.authors or []) if a]
        fields: list[tuple[str, str]] = []
        if title:
            fields.append(("title", "{" + _escape(title) + "}"))
        if authors:
            joined = " and ".join(_escape(a) for a in authors)
            fields.append(("author", "{" + joined + "}"))
        if p.year is not None:
            fields.append(("year", "{" + str(p.year) + "}"))
        if doi:
            fields.append(("doi", "{" + doi + "}"))
            fields.append(("url", "{https://doi.org/" + doi + "}"))
        # uid as a note so the link back to the corpus is preserved
        fields.append(("note", "{" + _escape(f"corpus uid: {p.uid}") + "}"))

        lines.append(f"@article{{{key},")
        for i, (name, value) in enumerate(fields):
            sep = "," if i < len(fields) - 1 else ""
            lines.append(f"  {name} = {value}{sep}")
        lines.append("}")
        lines.append("")

    return "\n".join(lines).rstrip("\n") + "\n"


__all__ = ["to_bibtex"]
