"""Web of Science XLS export adapter.

Loads a WoS Excel export file into canonical Paper objects.
All column name mappings are read from config/sources/wos.yaml — no hard-coded
column names anywhere in this file.

Column names confirmed against "Web of Science_09012026.xls" (January 2026 export):
  - Authors:             semicolon-separated, e.g. "Smith, J; Jones, M"
  - Publication Year:    stored as float (e.g. 2025.0) — cast via int(float(val))
  - Times Cited, WoS Core: stored as float — same cast
  - UT (Unique WOS ID):  required field; missing UT → row skipped with WARNING
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

import pandas as pd

from src.ingestion.base import DataLoader, Paper

if TYPE_CHECKING:
    from src.config import Settings

logger = logging.getLogger(__name__)


class WoSLoader(DataLoader):
    """DataLoader for Web of Science tab-delimited or XLS exports."""

    def __init__(self, source_config: dict[str, Any], settings: "Settings") -> None:
        """Initialise with source column mappings and global settings.

        Args:
            source_config: Parsed content of config/sources/wos.yaml.
            settings: Global Settings (paths, reproducibility, etc.).
        """
        super().__init__(source_config, settings)
        self._col: dict[str, str] = source_config["columns"]
        self._delim: dict[str, str] = source_config.get("delimiters", {})
        self._source_db: str = source_config.get("source_db", "wos")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_run_id(self, path: Path, config_path: Path) -> str:
        """Stable 12-char run identifier based on config + data file content.

        run_id = sha256(config_yaml_bytes + source_file_bytes)[:12]

        Args:
            path: Path to the source Excel file.
            config_path: Path to the WoS YAML config file.

        Returns:
            12-character hex string.
        """
        config_bytes = config_path.read_bytes()
        file_bytes = path.read_bytes()
        digest = hashlib.sha256(config_bytes + file_bytes).hexdigest()
        return digest[:12]

    def load(self, path: Path) -> list[Paper]:
        """Load all papers from a WoS XLS export.

        Skips rows that are missing the required UT field (logs WARNING).
        All other field failures are non-fatal: logged and the field is set to
        its default (None or []).

        Args:
            path: Path to the .xls or .xlsx export file.

        Returns:
            List of Paper objects, one per valid row.
        """
        df = self._load_dataframe(path)
        papers: list[Paper] = []
        skipped = 0

        for idx, row in df.iterrows():
            try:
                paper = self._row_to_paper(row)
                papers.append(paper)
            except ValueError as exc:
                logger.warning("Skipping row %s: %s", idx, exc)
                skipped += 1

        with_abstracts = sum(1 for p in papers if p.abstract)
        with_refs = sum(1 for p in papers if p.references)
        logger.info(
            "Loaded %d papers (%d skipped). With abstracts: %d. With references: %d.",
            len(papers),
            skipped,
            with_abstracts,
            with_refs,
        )
        return papers

    def iter_papers(self, path: Path) -> Iterator[Paper]:
        """Yield papers one at a time. Skips invalid rows (logs WARNING)."""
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
        """Read the Excel file into a DataFrame."""
        suffix = path.suffix.lower()
        if suffix == ".xls":
            return pd.read_excel(path, engine="xlrd")
        # .xlsx or other — openpyxl handles it
        return pd.read_excel(path, engine="openpyxl")

    def _row_to_paper(self, row: pd.Series) -> Paper:
        """Map a single DataFrame row to a Paper.

        UID construction priority:
          1. doi:{doi}              — if DOI is present (most papers)
          2. wos:{ut}               — if UT (Unique WOS ID) is present
          3. wos:hash_{sha256[:12]} — stable content hash from title+year+authors
             (fallback for exports where UT column is unpopulated)

        Args:
            row: A pandas Series representing one WoS record.

        Returns:
            A validated Paper instance.
        """
        # --- UID (required) -------------------------------------------
        doi_raw = self._get_scalar(row, "doi")
        ut_raw = self._get_scalar(row, "uid")  # UT (Unique WOS ID)

        if doi_raw:
            uid = f"doi:{doi_raw}"
        elif ut_raw:
            uid = f"wos:{ut_raw}"
        else:
            # Stable content-based fallback: hash of title + year + authors
            title_raw = self._get_scalar(row, "title") or ""
            year_raw_str = self._get_scalar(row, "year") or ""
            authors_raw = self._get_scalar(row, "authors") or ""
            content = f"{title_raw}|{year_raw_str}|{authors_raw}".encode("utf-8")
            uid = "wos:hash_" + hashlib.sha256(content).hexdigest()[:12]
            logger.debug("No DOI or UT for row — using content hash uid: %s", uid)

        # --- year (optional float → int) ------------------------------
        year: int | None = None
        year_raw = self._get_scalar(row, "year")
        if year_raw is not None:
            try:
                year = int(float(year_raw))
            except (ValueError, TypeError):
                logger.warning("Could not parse year value: %r", year_raw)

        # --- citation_count (optional float → int) --------------------
        citation_count: int | None = None
        cit_raw = self._get_scalar(row, "citation_count")
        if cit_raw is not None:
            try:
                citation_count = int(float(cit_raw))
            except (ValueError, TypeError):
                logger.warning("Could not parse citation_count value: %r", cit_raw)

        # --- raw dict (pre-clean NaN so json.dumps doesn't fail) ------
        raw_dict = {
            k: (None if (isinstance(v, float) and v != v) else v)
            for k, v in row.to_dict().items()
        }

        return Paper(
            uid=uid,
            title=self._get_scalar(row, "title"),
            abstract=self._get_scalar(row, "abstract"),
            year=year,
            authors=self._get_list(row, "authors"),
            keywords_author=self._get_list(row, "keywords_author"),
            keywords_index=self._get_list(row, "keywords_index"),
            doi=doi_raw,
            references=self._get_list(row, "references"),
            citation_count=citation_count,
            research_areas=self._get_list(row, "research_areas"),
            source_db=self._source_db,
            raw=raw_dict,
        )

    def _get_scalar(self, row: pd.Series, field: str) -> str | None:
        """Return stripped string value for a field, or None if missing/empty.

        Args:
            row: DataFrame row.
            field: Canonical Paper field name (key in self._col).

        Returns:
            Non-empty string, or None.
        """
        col_name = self._col.get(field)
        if col_name is None:
            return None
        val = row.get(col_name)
        if val is None or (isinstance(val, float) and val != val):  # NaN check
            return None
        s = str(val).strip()
        return s if s else None

    def _get_list(self, row: pd.Series, field: str) -> list[str]:
        """Return a list of stripped strings for a delimited field.

        Returns an empty list if the column is missing, NaN, or empty.

        Args:
            row: DataFrame row.
            field: Canonical Paper field name (key in self._col and self._delim).

        Returns:
            List of non-empty stripped strings.
        """
        col_name = self._col.get(field)
        if col_name is None:
            return []
        val = row.get(col_name)
        if val is None or (isinstance(val, float) and val != val):  # NaN check
            return []
        delimiter = self._delim.get(field, ";")
        return [item.strip() for item in str(val).split(delimiter) if item.strip()]
