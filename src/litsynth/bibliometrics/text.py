"""Normalisation of author names, titles and free text for reference matching."""

from __future__ import annotations

import logging
import re
import unicodedata

import pandas as pd

log = logging.getLogger(__name__)


SURNAME_PREFIXES = {
    "von", "van", "der", "den", "de", "del", "della", "di", "da",
    "dos", "das", "du", "la", "le", "el", "al", "bin", "ibn"
}
AUTHOR_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def normalize_text(text: str) -> str:
    if pd.isna(text): return ""
    text = str(text)
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def normalize_author(author: str) -> str:
    author = normalize_text(author)
    if not author: return ""
    author = re.sub(r"[(){}]", " ", author)
    author = author.replace(".", " ")
    author = re.sub(r"\bet\s+al\b", " ", author, flags=re.I)
    author = re.sub(r"[^a-z0-9\s\-\[\]]", " ", author)
    author = re.sub(r"\s+", " ", author).strip()

    if author.startswith("[") and author.endswith("]"): author = author[1:-1].strip()
    if not author: return ""

    parts = author.split()
    if not parts: return ""
    while parts and parts[-1] in AUTHOR_SUFFIXES: parts.pop()
    if not parts: return ""
    if len(parts) == 1 and parts[0].startswith(("anonymous", "anon")): return ""

    # Collect consecutive surname prefixes ("van der heijden" -> "van-der-heijden"), always keeping at least one token as the surname core.
    idx = 0
    surname_parts = []
    while idx < len(parts) - 1 and parts[idx] in SURNAME_PREFIXES:
        surname_parts.append(parts[idx])
        idx += 1
    surname_parts.append(parts[idx])
    idx += 1

    surname = "-".join(surname_parts)
    initials = "".join(p[0] for p in parts[idx:] if p)

    key = f"{surname}|{initials}".strip("|")
    if key.startswith(("anonymous", "anon")): return ""
    return key

def title_fingerprint(text: str, length: int | None = None) -> str:
    # reduce the title to letters/digits, so punctuation (curly vs. straight apostrophes) does not affect the comparison
    text = re.sub(r"[^a-z0-9 ]", "", normalize_text(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:length] if length else text
