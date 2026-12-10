"""Scopus CSV export adapter.

Loads a Scopus CSV (or XLSX) export into canonical Paper objects.
Column mappings are read from config/sources/scopus.yaml.

Verified against: Scopus_13.05.2026_Referenced Csikszentmihalyi.csv
  - Authors:         semicolon-separated initials format, e.g. "Li X.; Brazel J.F."
  - Year:            integer
  - Cited by:        integer citation count
  - EID:             Scopus-internal ID, e.g. "2-s2.0-105015396852"
  - DOI:             used as uid when present; EID-based uid is fallback
  - References:      long "; "-delimited string, but "; " also separates the
                     authors inside one reference; a reference ends at "(YYYY); "
                     (see ScopusLoader._get_references)
  - Document Type:   "Article" (journal articles only in the current export)
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from litsynth.ingestion.base import DataLoader, Paper

if TYPE_CHECKING:
    from litsynth.config import Settings

logger = logging.getLogger(__name__)


class ScopusLoader(DataLoader):
    """DataLoader for Scopus CSV / XLSX exports."""

    def __init__(self, source_config: dict[str, Any], settings: Settings) -> None:
        super().__init__(source_config, settings)
        self._col: dict[str, str] = source_config["columns"]
        self._delim: dict[str, str] = source_config.get("delimiters", {})
        self._source_db: str = source_config.get("source_db", "scopus")

    def compute_run_id(self, path: Path, config_path: Path) -> str:
        """Stable 12-char run_id.

        See DataLoader._digest_run_inputs for the full list of digested
        inputs (source config, data file, all stop-word files, preprocessing
        settings, and every config/models/*.yaml).
        """
        # Digest contract lives in DataLoader._digest_run_inputs (base.py) so
        # every adapter identifies a run the same way.
        return self._digest_run_inputs(config_path, path.read_bytes())

    def load(self, path: Path) -> list[Paper]:
        """Load all papers from a Scopus CSV or XLSX export.

        Deduplicates on uid (DOI or EID) — Scopus exports occasionally include
        the same paper twice (e.g., once as an early-access version and once as
        the final publication). The first occurrence is kept; subsequent
        duplicates are logged at WARNING and dropped.
        """
        df = self._load_dataframe(path)
        papers: list[Paper] = []
        seen_uids: set[str] = set()
        skipped = 0
        duplicates = 0
        for idx, row in df.iterrows():
            try:
                paper = self._row_to_paper(row)
            except ValueError as exc:
                logger.warning("Skipping row %s: %s", idx, exc)
                skipped += 1
                continue
            if paper.uid in seen_uids:
                logger.warning("Duplicate uid %s at row %s — keeping first occurrence.", paper.uid, idx)
                duplicates += 1
                continue
            seen_uids.add(paper.uid)
            papers.append(paper)

        with_abstracts = sum(1 for p in papers if p.abstract)
        if duplicates:
            logger.warning("Dropped %d duplicate records (same uid).", duplicates)
        logger.info(
            "Loaded %d papers (%d skipped, %d duplicates dropped). With abstracts: %d.",
            len(papers), skipped, duplicates, with_abstracts,
        )
        return papers

    def iter_papers(self, path: Path) -> Iterator[Paper]:
        df = self._load_dataframe(path)
        for idx, row in df.iterrows():
            try:
                yield self._row_to_paper(row)
            except ValueError as exc:
                logger.warning("Skipping row %s: %s", idx, exc)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_dataframe(self, path: Path) -> pd.DataFrame:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        # xlsx fallback
        return pd.read_excel(path, engine="openpyxl")

    def _row_to_paper(self, row: pd.Series) -> Paper:
        # uid: prefer DOI, fall back to scopus:{EID}
        doi = self._get_scalar(row, "doi")
        eid = self._get_scalar(row, "eid")
        if doi:
            uid = f"doi:{doi}"
        elif eid:
            uid = f"{self._source_db}:{eid}"
        else:
            raise ValueError("Row has neither DOI nor EID — cannot build uid.")

        year_raw = self._get_scalar(row, "year")
        year: int | None = None
        if year_raw is not None:
            try:
                year = int(float(year_raw))
            except (ValueError, TypeError):
                logger.warning("Could not parse year %r for uid=%s", year_raw, uid)

        citation_raw = self._get_scalar(row, "citation_count")
        citation_count: int | None = None
        if citation_raw is not None:
            try:
                citation_count = int(float(citation_raw))
            except (ValueError, TypeError):
                pass

        return Paper(
            uid=uid,
            title=self._get_scalar(row, "title"),
            abstract=self._get_scalar(row, "abstract"),
            year=year,
            authors=self._get_list(row, "authors"),
            keywords_author=self._get_list(row, "keywords_author"),
            keywords_index=self._get_list(row, "keywords_index"),
            doi=doi,
            references=self._get_references(row),
            citation_count=citation_count,
            research_areas=[],   # Scopus uses Source title, not Research Areas
            source_db=self._source_db,
            raw=dict(row),
        )

    def _get_scalar(self, row: pd.Series, field: str) -> str | None:
        col_name = self._col.get(field)
        if col_name is None:
            return None
        val = row.get(col_name)
        if val is None or (isinstance(val, float) and val != val):
            return None
        s = str(val).strip()
        return s if s else None

    def _get_references(self, row: pd.Series) -> list[str]:
        """The cited references of a row, one item per reference.

        Scopus separates references with the configured delimiter ("; "), but the
        same delimiter separates the authors inside a reference:
        "Davis F.D.; Bagozzi R.P., User acceptance of ..., (1989); Csikszentmihalyi M., ...".
        Every Scopus reference ends in its year in parentheses, so only a delimiter
        right after "(YYYY)" ends a reference; splitting on every delimiter cut the
        flow corpus's 172,831 references into 384,274 fragments. A reference without
        a parenthesised year stays joined to the next one.
        """
        col_name = self._col.get("references")
        if col_name is None:
            return []
        val = row.get(col_name)
        if val is None or (isinstance(val, float) and val != val):
            return []
        delimiter = re.escape(self._delim.get("references", "; ").strip())
        parts = re.split(rf"(?<=\(\d{{4}}\)){delimiter}\s*", str(val))
        return [part.strip() for part in parts if part.strip()]

    def _get_list(self, row: pd.Series, field: str) -> list[str]:
        col_name = self._col.get(field)
        if col_name is None:
            return []
        val = row.get(col_name)
        if val is None or (isinstance(val, float) and val != val):
            return []
        delimiter = self._delim.get(field, ";")
        return [item.strip() for item in str(val).split(delimiter) if item.strip()]
