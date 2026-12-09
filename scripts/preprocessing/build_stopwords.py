"""Generate the union English-stopwords file for the preprocessing pipeline.

Reads:
  - The original custom 47-word academic-boilerplate list (preserved verbatim)
  - sklearn ENGLISH_STOP_WORDS
  - spaCy STOP_WORDS
  - gensim STOPWORDS
  - config/stopwords/flow/stopwords_keep.txt (whitelist of public-list words
    that ARE domain signal — subtracted from the public-list union)

Writes:
  config/stopwords/flow/stopwords.txt with section headers + provenance.

Modes:
  python scripts/preprocessing/build_stopwords.py            # regenerate
  python scripts/preprocessing/build_stopwords.py --check    # CI: exit non-zero on drift
"""

from __future__ import annotations

import argparse
import importlib.metadata
import sys
from datetime import date
from pathlib import Path

from litsynth.paths import PROJECT_ROOT

STOPWORDS_PATH = PROJECT_ROOT / "src" / "preprocessing" / "stopwords.txt"
KEEP_PATH = PROJECT_ROOT / "src" / "preprocessing" / "stopwords_keep.txt"

# Original custom academic-boilerplate list — pasted verbatim from the
# state of stopwords.txt before this generator existed. Preserved as
# the canonical "academic boilerplate" section so future revisions can
# always see what the human-curated set was.
ORIGINAL_CUSTOM = [
    # Wilden-style academic boilerplate
    "study", "result", "finding", "analysis", "method", "approach", "datum",
    "sample", "measure", "variable", "hypothesis", "conclusion", "literature",
    "paper", "article", "author", "figure", "table", "section", "note",
    "respondent", "questionnaire", "number", "type", "form", "level", "factor",
    "item", "group", "effect", "difference", "relationship", "association",
    "score", "value", "mean", "rate", "term", "review", "aim", "purpose",
    "implication", "contribution", "limitation", "future", "research",
    # Corpus-specific: focal author surname (replaced per corpus, see --focal-surname)
    "csikszentmihalyi",
]
FOCAL_PLACEHOLDER = "csikszentmihalyi"

# Promoted 2026-09-03 from the concept-level filter lists that the
# `clean_v3` / `combined_v3` co-occurrence variants used (EXTRA_STOPWORDS_V2/V3
# in scripts/benchmarks/run_cooccurrence_variant.py). Only classes that are NOT content
# for ANY method are promoted here; generic content nouns ("work", "time",
# "practice", …) stay in config/stopwords/flow/concept_stoplist.txt, which the
# co-occurrence track alone applies.
#
# 2026-09-07: publisher/copyright names were REMOVED from this list again.
# Stop-listing them was the wrong fix — it deleted "elsevier" but exposed the
# rest of the trailer ("limited", "nature", "right") as bare tokens. The
# trailer is now cut from the abstract text itself before tokenisation
# (preprocessing.strip_copyright_trailer), which fixes every method at once.
PROMOTED_ACADEMIC_RESIDUE = [
    # "research", "paper", "article", "author" are already in ORIGINAL_CUSTOM
    "journal", "researcher", "scholar", "practitioner", "evidence", "insight",
]
PROMOTED_GEOGRAPHIC = [
    # study SETTINGS, not research themes (GEO_STOPWORD_PARTS in the variant
    # script, verbatim) — plus "university" as an institutional setting.
    "china", "chinese", "korea", "korean", "taiwan", "japan", "japanese",
    "india", "indian", "indonesia", "malaysia", "vietnam", "thailand",
    "singapore", "pakistan", "iran", "turkey", "turkish", "germany",
    "german", "france", "french", "italy", "italian", "spain", "spanish",
    "netherlands", "dutch", "norway", "sweden", "finland", "denmark",
    "poland", "portugal", "greece", "brazil", "mexico", "canada",
    "canadian", "australia", "australian", "zealand", "america",
    "american", "usa", "europe", "european", "asia", "asian", "africa",
    "african", "england", "london", "york", "hong", "kong", "ghana",
    "nigeria", "egypt", "israel", "saudi", "arabia", "emirates", "dubai",
    "university",
]
PROMOTED = PROMOTED_ACADEMIC_RESIDUE + PROMOTED_GEOGRAPHIC

# 2026-09-08 — research-genre vocabulary and rhetorical residue, added after
# the corpus-v4 stop-list audit. Two groups:
#   (a) words that describe the *form* of a study, not its subject —
#       "significant", "empirical", "antecedent", "framework", "survey",
#       "interview", "validity" …; on v4 they sat in 5–13% of documents and
#       "structural_equation_modeling" was a top node of the flow community;
#   (b) leftovers of academic phrasing that survive the POS filter as nouns —
#       "example", "suggestion" (as in "we suggest"), "regard", "respect",
#       "date" ("to date"), "avenue", "light" ("shed light"), "line"
#       ("in line with"), "subject" ("between-subject design"), "discussion".
# Removed BEFORE phrase detection, so every phrase containing them stops
# forming too. Checked on v4: every such phrase is itself method or rhetoric
# (theoretical_practical, conceptual_framework, depth_interview,
# online_survey, structural_equation_modeling via "equation"); the only
# content casualties are practical_wisdom (3 docs) and negative_consequence
# (11 docs). Adjectives like "positive", "new", "social" are deliberately NOT
# here — they head content phrases (positive_psychology, positive_emotion,
# new_product, social_medium).
GENRE_RESIDUE = [
    # (a) form-of-study vocabulary
    "significant", "empirical", "theoretical", "practical", "managerial",
    "antecedent", "consequence", "mediator", "moderator", "construct",
    "framework", "survey", "interview", "observation", "validity",
    "reliability", "equation", "methodology", "originality",
    # (b) rhetorical residue
    "example", "suggestion", "regard", "respect", "date", "avenue", "light",
    "line", "subject", "discussion", "guidance",
]


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _load_keep_list(keep_path: Path = KEEP_PATH) -> set[str]:
    if not keep_path.exists():
        return set()
    return {
        line.strip().lower()
        for line in keep_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }


def _public_lists() -> dict[str, set[str]]:
    """Return {provider_name: stopword_set} for the three integrated lists."""
    from gensim.parsing.preprocessing import STOPWORDS as GENSIM
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SKLEARN
    from spacy.lang.en.stop_words import STOP_WORDS as SPACY

    return {
        "sklearn": {w.lower() for w in SKLEARN},
        "spaCy": {w.lower() for w in SPACY},
        "gensim": {w.lower() for w in GENSIM},
    }


def _render(focal_surname: str = FOCAL_PLACEHOLDER, keep_path: Path = KEEP_PATH) -> str:
    """The stop-list file for one corpus.

    The components are shared; only the focal author's surname and the keep-list are
    corpus-specific (2026-09-12). With the defaults this reproduces the flow corpus file."""
    keep = _load_keep_list(keep_path)
    public = _public_lists()
    # The keep-list is subtracted from every section, the hand-written ones included, so a
    # corpus can return a shared entry on evidence (2026-09-13); for the flow corpus the
    # keep-list meets only the public lists, so its file is unchanged.
    custom = [focal_surname if w == FOCAL_PLACEHOLDER else w for w in ORIGINAL_CUSTOM if w not in keep]
    original = set(custom)
    promoted = [w for w in PROMOTED if w not in original and w not in keep]
    genre = [w for w in GENRE_RESIDUE
             if w not in original and w not in promoted and w not in keep]

    # Per-provider unique entries (each section shows only what THAT
    # provider contributed beyond the original custom list + earlier
    # providers). This makes the file diff-readable rather than a
    # flat alphabetical blob.
    accumulated = set(original) | set(promoted) | set(genre)
    sections: list[tuple[str, list[str]]] = []
    for name in ("sklearn", "spaCy", "gensim"):
        new = sorted((public[name] - accumulated) - keep)
        sections.append((name, new))
        accumulated |= public[name]

    final_count = len((set(original) | set(promoted) | set(genre) | public["sklearn"]
                       | public["spaCy"] | public["gensim"]) - keep)

    versions = {n: _pkg_version(n) for n in ("scikit-learn", "spacy", "gensim")}

    lines: list[str] = []
    lines.append("# Generated by scripts/preprocessing/build_stopwords.py")
    lines.append(f"# Build date: {date.today().isoformat()}")
    lines.append(f"# scikit-learn={versions['scikit-learn']} "
                 f"(sklearn ENGLISH_STOP_WORDS, {len(public['sklearn'])} entries)")
    lines.append(f"# spaCy={versions['spacy']} "
                 f"(spacy.lang.en.stop_words.STOP_WORDS, {len(public['spaCy'])} entries)")
    lines.append(f"# gensim={versions['gensim']} "
                 f"(gensim.parsing.preprocessing.STOPWORDS, {len(public['gensim'])} entries)")
    lines.append(f"# Custom academic boilerplate: {len(original)} entries (preserved verbatim).")
    lines.append(f"# Promoted from concept filters (2026-09-03): {len(promoted)} entries "
                 f"(academic residue, geographic settings).")
    lines.append(f"# Research-genre vocabulary and rhetorical residue (2026-09-08): "
                 f"{len(genre)} entries.")
    lines.append(f"# Keep-list (subtracted): {len(keep)} entries — see stopwords_keep.txt.")
    lines.append(f"# Final union: {final_count} entries.")
    lines.append("#")
    lines.append("# REVERT: this file is generated; restore the pre-generator copy")
    lines.append("# from git (the commit that introduced scripts/preprocessing/build_stopwords.py)")
    lines.append("# then re-run the pipeline to revert run_id and reuse the cached corpus.")
    lines.append("#")
    lines.append("# CACHE NOTE: src/litsynth/ingestion/base.py::DataLoader.compute_run_id digests")
    lines.append("# this file. Editing it (or scripts/preprocessing/build_stopwords.py regenerating it)")
    lines.append("# will yield a new run_id and trigger fresh preprocessing on the next run.")
    lines.append("")
    lines.append("# ======================================================================")
    lines.append("# Section 1 — Custom academic boilerplate (original 47 entries)")
    lines.append("# Wilden-style: terms that occur frequently in academic writing but")
    lines.append("# carry no thematic value (Wilden 2018 appendix discussion of Leximancer).")
    lines.append("# Plus the focal-author surname.")
    lines.append("# ======================================================================")
    for w in custom:
        lines.append(w)
    lines.append("")
    lines.append("# ======================================================================")
    lines.append("# Section 2 — Promoted from the co-occurrence concept filters (2026-09-03)")
    lines.append("# Academic residue and geographic/institutional study settings. Publisher")
    lines.append("# names are NOT here (2026-09-07): the copyright trailer is cut from the")
    lines.append("# abstract text instead (preprocessing.strip_copyright_trailer). Generic")
    lines.append("# content nouns live in config/stopwords/flow/concept_stoplist.txt.")
    lines.append("# ======================================================================")
    for w in promoted:
        lines.append(w)
    lines.append("")
    lines.append("# ======================================================================")
    lines.append("# Section 3 — Research-genre vocabulary and rhetorical residue (2026-09-08)")
    lines.append("# Words that describe the form of a study (significant, empirical,")
    lines.append("# antecedent, framework, survey, interview, validity, equation …) and")
    lines.append("# leftovers of academic phrasing (example, regard, date, avenue, light,")
    lines.append("# line, subject …). Found by the corpus-v4 stop-list audit; phrase")
    lines.append("# collisions checked — see GENRE_RESIDUE in scripts/preprocessing/build_stopwords.py.")
    lines.append("# ======================================================================")
    for w in genre:
        lines.append(w)
    lines.append("")
    for name, new_words in sections:
        lines.append("# ======================================================================")
        lines.append(f"# Section — {name} (entries unique to this provider, sorted)")
        lines.append(f"# Count: {len(new_words)}")
        lines.append("# ======================================================================")
        for w in new_words:
            lines.append(w)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true",
                   help="CI mode: exit 1 if the file would change.")
    p.add_argument("--focal-surname", default=FOCAL_PLACEHOLDER,
                   help="surname of the focal work's author, removed because every document cites it")
    p.add_argument("--keep-file", type=Path, default=KEEP_PATH,
                   help="per-corpus keep-list of public-list words that are subject matter")
    p.add_argument("--out", type=Path, default=STOPWORDS_PATH,
                   help="output file (one per corpus)")
    args = p.parse_args()
    out = args.out

    new_content = _render(args.focal_surname, args.keep_file)

    if args.check:
        if not out.exists():
            print(f"FAIL: {out} missing")
            return 1
        current = out.read_text(encoding="utf-8")
        if current != new_content:
            print(f"FAIL: {out} drift detected — run "
                  f"scripts/preprocessing/build_stopwords.py to regenerate.")
            return 1
        print(f"OK: {out} is in sync.")
        return 0

    out.write_text(new_content, encoding="utf-8")
    n_lines = new_content.count("\n")
    n_words = sum(
        1 for line in new_content.splitlines()
        if line.strip() and not line.startswith("#")
    )
    print(f"Wrote {out} ({n_lines} lines, {n_words} stopwords).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
