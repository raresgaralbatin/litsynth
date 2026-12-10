"""Parse Scopus cited-reference strings into canonical keys `surname|initials|year|title`,
and merge near-identical keys (typo/OCR/spelling variants of one work) with rapidfuzz."""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from rapidfuzz import fuzz, process

from litsynth.bibliometrics.config import BibliometricsConfig
from litsynth.bibliometrics.text import normalize_author, normalize_text

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ParsedReference:
    """Structured fields of a single Scopus reference."""
    author: str | None   # raw first-author chunk, e.g. "Davis F.D."
    year: str | None
    title: str | None    # full title (may contain commas)
    source: str | None   # journal / book, else None


# Trailing metadata peeled off the end of a reference
_TAIL_RE = re.compile(r"""
      pp?\.?\s*[\divxlc]+\s*[-–]\s*[\divxlc]+     # page range
    | pp?\.?\s*\d+                                # single page
    | \d{1,4}(?:\s*[-–]\s*\d{1,4})?               # volume / issue, optionally a range
    | (?:no|nr|n|vol|v|iss)\.?\s*\d+              # 'no. 1', 'vol. 18'
""", re.I | re.X)
_MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "spring", "summer", "fall", "autumn", "winter",
}


def _is_tail_metadata(seg: str) -> bool:
    return bool(
        _TAIL_RE.fullmatch(seg)
        # roman volume number, uppercase only so title words like 'civic' don't match
        or (seg.isupper() and re.fullmatch(r"[IVXLCDM]{1,7}", seg))
        or seg.strip().rstrip(".").lower() in _MONTHS
    )


def _ends_in_initials(chunk: str) -> bool:
    """Does the author chunk end in initials ('Davis F.D.', 'Csikszentmihalyi M')?
    Initials are a short all-caps token (1-4 letters, dots/hyphens ignored)."""
    tokens = chunk.split()
    if not tokens:
        return False
    last = tokens[-1].replace(".", "").replace("-", "")
    return 1 <= len(last) <= 4 and last.isalpha() and last.isupper()


def _looks_like_author_block(segment: str) -> bool:
    """Is the first comma segment an author block? Authors are ';'-separated and end in initials."""
    chunks = [c.strip() for c in segment.split(";") if c.strip()]
    if not chunks:
        return False
    hits = sum(1 for c in chunks if _ends_in_initials(c))
    return hits >= max(1, len(chunks) // 2)


def parse_reference(ref: str) -> ParsedReference:
    """Split a Scopus reference into author/year/title/source."""
    ref = str(ref).strip()

    # 1. Year: prefer a trailing "(YYYY)"; else the last bare year.
    m = re.search(r"\(((?:19|20)\d{2})\)\s*$", ref)
    if m:
        year = m.group(1)
        body = ref[:m.start()].rstrip(", ")
    else:
        bare = re.findall(r"\b(?:19|20)\d{2}\b", ref)
        year = bare[-1] if bare else None
        body = ref

    segments = [s.strip() for s in body.split(",") if s.strip()]

    # 2. Author block = first segment (if it looks like authors); first author is the
    #    first ';'-chunk.
    author = None
    if segments and _looks_like_author_block(segments[0]):
        author = segments[0].split(";")[0].strip()
        segments = segments[1:]

    # 3. Peel the tail: pages, volume, issue (from the right).
    while segments and _is_tail_metadata(segments[-1]):
        segments.pop()

    # 4. Split the rest: >=2 segments -> last is source, the rest the title;
    #    exactly 1 segment -> title only (e.g. book without journal).
    source = None
    if len(segments) >= 2:
        source = segments[-1]
        title = ", ".join(segments[:-1])
    elif len(segments) == 1:
        title = segments[0]
    else:
        title = None

    return ParsedReference(author=author, year=year, title=title, source=source)


def make_reference_key(ref: str, stats: Counter, cfg: BibliometricsConfig) -> str | None:
    """Build the co-citation key 'surname initials|year|title' from a reference."""
    ref = str(ref).strip()
    if not ref:
        return None
    stats["total_refs"] += 1

    parsed = parse_reference(ref)
    if not parsed.year or not parsed.title:
        stats["discarded_refs"] += 1
        return None

    # drop any pipe from the author so it cannot collide with the key separator
    author = (normalize_author(parsed.author or "") or "anonymous").replace("|", " ")

    clean_title = normalize_text(parsed.title)[:cfg.title_max_len]
    # discard titles without real text (e.g. only digits/symbols)
    if len(clean_title) < 5 or not re.search(r"[a-z]", clean_title):
        stats["discarded_refs"] += 1
        return None

    stats["native_keys"] += 1
    return f"{author}|{parsed.year}|{clean_title}"


def parse_cited_references(refs: list[str], stats: Counter, cfg: BibliometricsConfig) -> set[str]:
    """Canonical keys of one paper's cited references (``Paper.references``).

    The Scopus adapter already split the reference cell at "(YYYY); ", the rule this
    function applied to the raw cell before (litsynth.ingestion.scopus).
    """
    if not isinstance(refs, list):
        return set()
    keys = {make_reference_key(raw, stats, cfg) for raw in refs}
    return keys - {None}


def build_canonical_key_map(keys, threshold: int) -> dict[str, str]:
    """Merge near-identical citations (typos, apostrophe variants, slightly different title spellings
    and the same work cited under different edition/reprint years) onto one canonical key."""

    blocks = defaultdict(list)
    for k in keys:
        author, _year, title = k.split("|", 2)
        surname = author.split()[0] if author.split() else author
        blocks[surname].append((k, title))

    canonical = {}
    for surname in sorted(blocks):
        items = blocks[surname]
        if surname == "anonymous" or len(items) == 1:
            canonical.update({k: k for k, _title in items})
            continue

        # longest title first -> preferred representative; key as tie-breaker
        items = sorted(items, key=lambda kt: (-len(kt[1]), kt[0]))
        item_keys = [k for k, _ in items]
        titles = [t for _, t in items]

        scores = process.cdist(titles, titles, scorer=fuzz.token_sort_ratio, workers=-1)
        reps = []  # block-local indices chosen as representatives
        for i in range(len(items)):
            match = next((r for r in reps if scores[i, r] >= threshold), None)
            if match is None:
                reps.append(i)
                match = i
            canonical[item_keys[i]] = item_keys[match]

    return canonical
