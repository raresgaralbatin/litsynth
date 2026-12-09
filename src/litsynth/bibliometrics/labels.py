"""Display labels for papers and clusters: sentence-case titles, APA-like citations.

``LabelFormatter`` holds the manual overrides of one run and records which of them
matched, so a misspelt override is reported instead of silently ignored. (In the
original notebook this was module-level state.)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from litsynth.bibliometrics.config import LabelOverrides
from litsynth.bibliometrics.text import SURNAME_PREFIXES

EDGE_PUNCT = "\"'()[]{}.,;:!?<>“”‘’«»–—…*"


def _word_core(token: str) -> str:
    """Strip edge punctuation, keep inner marks (self–brand, don't)."""
    return token.strip(EDGE_PUNCT)


def _format_word(core: str, shouty: bool) -> str:
    """Sentence-case rule for a single word: lowercase, but acronyms and inner capitals are kept."""
    for sep in ("-", "–"):
        if sep in core:
            return sep.join(_format_word(part, shouty) if part else part for part in core.split(sep))
    low = core.lower()
    if not shouty and core not in (low, low.capitalize()):
        return core  # keep unusual casing (acronym, inner capital)
    return low


def _is_initials_token(token: str) -> bool:
    """True for author initials: 'J.E.', 'M.', 'JE', or lowercase key initials 'dl'."""
    stripped = re.sub(r"[.\-]", "", token)
    if not stripped.isalpha():
        return False
    if "." in token:
        return len(stripped) <= 4   # 'J.E.', 'M.', 'C.A.'
    if stripped.isupper():
        return len(stripped) <= 4   # 'JE', 'YW'
    if stripped.islower():
        return len(stripped) <= 3   # co-citation keys: 'c', 'dl', 'mep'
    return False


def strip_initials(author: str) -> str:
    """'Perry-Smith J.E.' -> 'Perry-Smith'."""
    tokens = str(author).strip().split()
    while len(tokens) > 1 and _is_initials_token(tokens[-1]):
        tokens.pop()
    return " ".join(tokens)


@dataclass
class LabelFormatter:
    """Formats titles and citations, applying the manual overrides of one run."""

    overrides: LabelOverrides = field(default_factory=LabelOverrides)
    title_max_len: int = 150
    used: set[str] = field(default_factory=set)

    def _override(self, label: str, overrides: dict[str, str]) -> str:
        """Replace a generated label by its manual counterpart, ignoring spacing and case."""
        key = " ".join(str(label).split()).lower()
        for old, new in overrides.items():
            if " ".join(str(old).split()).lower() == key:
                self.used.add(old)
                return new
        return label

    def cluster(self, label: str) -> str:
        """A generated cluster theme, or its manual replacement."""
        return self._override(label, self.overrides.clusters)

    def title(self, title: str, truncated: bool = False, max_len: int | None = None) -> str:
        """Normalize a title to sentence case; mark titles cut at ``max_len`` with an ellipsis."""
        if max_len is None:
            max_len = self.title_max_len
        raw = str(title)
        text = re.sub(r"\s+", " ", raw).strip()
        if not text or text.lower() == "nan":
            return ""

        manual = self._override(text, self.overrides.papers)
        if manual != text:
            return manual

        letters = [ch for ch in text if ch.isalpha()]
        shouty = bool(letters) and sum(ch.isupper() for ch in letters) / len(letters) > 0.7

        out_tokens = []
        for token in text.split(" "):
            core = _word_core(token)
            if not core or not any(ch.isalpha() for ch in core):
                out_tokens.append(token.lower() if shouty else token)
                continue
            out_tokens.append(token.replace(core, _format_word(core, shouty), 1))
        result = " ".join(out_tokens)

        match = re.search(r"[^\W\d_]", result)
        if match:
            i = match.start()
            first_word = _word_core(result[i:].split(" ")[0])
            if first_word == first_word.lower():
                result = result[:i] + result[i].upper() + result[i + 1:]

        if truncated and len(raw) >= max_len:
            if raw.endswith(" "):
                result += " …"
            else:
                cut = result.rfind(" ")
                if cut > 0:
                    result = result[:cut].rstrip(" ,;:-") + " …"
        return result

    def citation(self, node_data: dict) -> str:
        """APA-like short reference without initials.

        Three or more authors -> 'First et al. (year)', two -> 'First & Second (year)',
        one -> 'First (year)'.
        """
        authors_raw = str(node_data.get("authors", "")).strip()
        authors = [a.strip() for a in authors_raw.split(";")
                   if a.strip() and a.strip().lower() != "nan"]

        if not authors:
            name = "Unknown"
        else:
            first = strip_initials(authors[0])
            if first.islower():  # normalized co-citation key -> capitalize the surname
                parts = [part.capitalize() for part in first.split("-")]
                separator = " " if first.split("-")[0] in SURNAME_PREFIXES else "-"
                first = separator.join(parts)
            if len(authors) >= 3:
                name = f"{first} et al."
            elif len(authors) == 2:
                name = f"{first} & {strip_initials(authors[1])}"
            else:
                name = first

        year = pd.to_numeric(node_data.get("year"), errors="coerce")
        citation = f"{name} ({int(year)})" if pd.notna(year) and year > 0 else name
        return self._override(citation, self.overrides.papers)

    def unmatched(self) -> list[str]:
        """Overrides that never matched a generated label (probably misspelt)."""
        return [old for old in (*self.overrides.papers, *self.overrides.clusters)
                if old not in self.used]
