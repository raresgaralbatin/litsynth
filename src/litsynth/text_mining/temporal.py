"""Phase 6: Temporal analysis — connectivity tables and cross-track agreement.

Replicates Wilden et al. (2018) Appendix A5 (connectivity table) for all four
topic-modeling tracks, implements dynamic BERTopic for native temporal modeling,
computes cross-track Pearson correlation and Gini concentration metrics, and
optionally runs LLM temporal analysis when real extraction data is present.

Wilden A5 format reference (from the appendix):
  - Rows: years (descending, most recent first)
  - Columns: themes ranked by their "connectivity" within that year
  - Values: connectivity %, where the most-central theme = 100% and others
    are relative to it. In our replication we use raw topic prevalence %
    (papers assigned to topic t in year y / total papers in year y * 100)
    because our models do not produce Leximancer-style centrality scores.
    The format, flagging conventions and presentation are matched exactly.
  - Low-confidence years (below min_papers_per_year): marked with asterisk
  - Cells below min_connectivity_pct: shown as "—" not "0" (Wilden convention)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger(__name__)


# =============================================================================
# Settings
# =============================================================================


@dataclass
class TemporalSettings:
    """Loaded from config/temporal.yaml. Constructor takes the raw dict."""

    min_papers_per_year: int = 3
    rolling_window: int = 5
    show_rolling_average: bool = True
    year_range_auto: bool = True
    year_start: int = 1975
    year_end: int = 2025
    # connectivity
    min_connectivity_pct: float = 5.0
    top_n_themes_display: int = 10
    sort_by: str = "total_prevalence"
    # wilden
    connectivity_decimal_places: int = 0
    show_rank_not_pct: bool = False
    # export
    formats: list[str] = field(default_factory=lambda: ["csv", "parquet", "xlsx"])
    # dynamic bertopic
    nr_bins: int = 10
    global_tuning: bool = True
    evolution_tuning: bool = True
    # Explicit (first_year, last_year) windows, inclusive; replace nr_bins when set.
    windows: list[tuple[int, int]] = field(default_factory=list)
    windows_by_dataset: dict[str, list[tuple[int, int]]] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path) -> TemporalSettings:
        """Load from config/temporal.yaml."""
        if not path.exists():
            raise FileNotFoundError(f"Temporal config not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        t = raw.get("temporal", {})
        c = raw.get("connectivity", {})
        w = raw.get("wilden_replication", {})
        e = raw.get("export", {})
        db = raw.get("dynamic_bertopic", {})
        return cls(
            min_papers_per_year=int(t.get("min_papers_per_year", 3)),
            rolling_window=int(t.get("rolling_window", 5)),
            show_rolling_average=bool(t.get("show_rolling_average", True)),
            year_range_auto=bool(t.get("year_range_auto", True)),
            year_start=int(t.get("year_start", 1975)),
            year_end=int(t.get("year_end", 2025)),
            min_connectivity_pct=float(c.get("min_connectivity_pct", 5.0)),
            top_n_themes_display=int(c.get("top_n_themes_display", 10)),
            sort_by=str(c.get("sort_by", "total_prevalence")),
            connectivity_decimal_places=int(w.get("connectivity_decimal_places", 0)),
            show_rank_not_pct=bool(w.get("show_rank_not_pct", False)),
            formats=list(e.get("formats", ["csv", "parquet", "xlsx"])),
            nr_bins=int(db.get("nr_bins", 10)),
            global_tuning=bool(db.get("global_tuning", True)),
            evolution_tuning=bool(db.get("evolution_tuning", True)),
            windows=[(int(a), int(b)) for a, b in (db.get("windows") or [])],
            windows_by_dataset={str(k): [(int(a), int(b)) for a, b in (v or [])]
                                for k, v in (db.get("windows_by_dataset") or {}).items()},
        )


# =============================================================================
# Result dataclasses
# =============================================================================


@dataclass
class ConnectivityTable:
    """Connectivity table for one topic-modeling track.

    All percentages are raw: (papers in topic t in year y) / (papers in year y) * 100.
    This differs from Wilden's Leximancer connectivity (centrality-relative) but
    produces an equivalent format for visual comparison.
    """

    track: str
    table: pd.DataFrame                    # years (rows, ascending) × topics (cols), float %
    low_confidence_years: list[int]        # years with < min_papers_per_year papers
    topic_names: list[str]                 # ordered list matching table columns
    peak_years: dict[str, int]             # topic → year of maximum connectivity
    first_appearance: dict[str, int]       # topic → first year connectivity > 0
    total_prevalence: dict[str, float]     # topic → mean connectivity across years


@dataclass
class DynamicBERTopicResult:
    """Output of BERTopic's topics_over_time() method."""

    topics_over_time_df: pd.DataFrame      # BERTopic native: Topic, Words, Frequency, Timestamp
    topic_labels: dict[int, str]           # topic_id → llm_label or label_auto
    nr_bins: int
    bin_edges: list[int]                   # approximate year boundaries of bins
    windows: list[list[int]] = field(default_factory=list)   # explicit [first, last] windows, if used


@dataclass
class LLMTemporalResult:
    """Year-by-year distributions for LLM-extracted fields.

    When is_mock=True all DataFrames have the correct column structure but
    zero rows, so downstream code can always call .columns without branching.
    """

    is_mock: bool
    flow_engagement_by_year: pd.DataFrame
    methodology_by_year: pd.DataFrame
    level_of_analysis_by_year: pd.DataFrame
    flow_dimensions_by_year: pd.DataFrame
    domain_by_year: pd.DataFrame
    relationship_direction_by_year: pd.DataFrame
    mean_confidence_by_year: pd.Series


@dataclass
class CrossTrackAgreement:
    """Pairwise Pearson correlation between track connectivity vectors per year,
    and per-year Gini concentration coefficients."""

    pairwise_correlations: dict[str, pd.DataFrame]
    # "track_a_vs_track_b" → DataFrame(year, correlation)
    gini_by_year: pd.DataFrame
    # columns: year, cooccurrence_gini, bertopic_gini, lda_gini, nmf_gini
    agreement_summary: str
    # Programmatically generated narrative summary string.


# =============================================================================
# Helpers
# =============================================================================


def _gini(arr: np.ndarray) -> float:
    """Gini coefficient of an array of non-negative values.

    Returns 0.0 for arrays with all-zero or single-element values.
    Range: [0, 1]. High Gini = one element dominates.
    """
    arr = arr[arr >= 0]
    if arr.size == 0 or arr.sum() == 0:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    cumsum = np.cumsum(arr)
    return float((2 * np.sum((np.arange(1, n + 1)) * arr) / (n * cumsum[-1])) - (n + 1) / n)


def _papers_per_year(df: pd.DataFrame, year_col: str = "year") -> pd.Series:
    """Count papers per year from any DataFrame with a year column."""
    return df.dropna(subset=[year_col]).groupby(year_col).size()


def _year_range(
    df: pd.DataFrame, settings: TemporalSettings, year_col: str = "year"
) -> tuple[int, int]:
    """Determine year range: dynamic from data or manual from config."""
    valid = df.dropna(subset=[year_col])[year_col]
    if settings.year_range_auto:
        return int(valid.min()), int(valid.max())
    return settings.year_start, settings.year_end


# =============================================================================
# TemporalAnalyzer
# =============================================================================


class TemporalAnalyzer:
    """Orchestrates all Phase 6 computations.

    Config is loaded from config/temporal.yaml. Phase outputs are loaded
    on construction and validated for year-coverage consistency. All heavy
    computation is lazy — called explicitly from the notebook or tests.
    """

    def __init__(
        self,
        run_id: str,
        outputs_base: Path,
        processed_dir: Path,
        config_path: Path = Path("config/temporal.yaml"),
        dataset: str | None = None,
    ) -> None:
        self.run_id = run_id
        self.dataset = dataset
        self.outputs_base = outputs_base
        self.run_dir = outputs_base / run_id
        self.processed_dir = processed_dir
        self.settings = TemporalSettings.from_yaml(config_path)

        # Load canonical papers (always needed for year normalization)
        papers_path = processed_dir / f"papers_{run_id}.parquet"
        if not papers_path.exists():
            raise FileNotFoundError(f"Canonical papers not found: {papers_path}")
        self.papers = pd.read_parquet(papers_path)

        # Year coverage
        n_total = len(self.papers)
        n_null = self.papers["year"].isna().sum()
        if n_null > 0:
            log.warning(
                "Dropping %d/%d papers with missing year (%.1f%%)",
                n_null, n_total, 100 * n_null / n_total,
            )
        self.papers_valid = self.papers.dropna(subset=["year"]).copy()
        self.papers_valid["year"] = self.papers_valid["year"].astype(int)
        self.ppy = _papers_per_year(self.papers_valid)  # papers per year Series

        y_min, y_max = _year_range(self.papers_valid, self.settings)
        self.year_min = y_min
        self.year_max = y_max
        self.all_years = list(range(y_min, y_max + 1))

        lc_years = [
            y for y in self.all_years
            if self.ppy.get(y, 0) < self.settings.min_papers_per_year
        ]
        self.low_confidence_years = lc_years

        self._log_year_summary()

        # Load phase outputs (lazy-ish: fail loudly if missing)
        self._cooc_ct: pd.DataFrame = pd.read_parquet(
            self.run_dir / "cooccurrence/connectivity_table.parquet"
        )
        self._bt_doc_topics: pd.DataFrame = pd.read_parquet(
            self.run_dir / "bertopic/doc_topics.parquet"
        )
        with open(self.run_dir / "bertopic/topic_keywords.json") as f:
            self._bt_keywords: dict[str, Any] = json.load(f)
        # LDA is optional since the production csik pipeline runs NMF-only
        # (the --research-classical flag is required to fit LDA). When absent
        # we skip the LDA connectivity track downstream rather than crashing
        # on a missing parquet here.
        lda_parquet = self.run_dir / "classical/lda_doc_topics.parquet"
        self._lda_doc_topics: pd.DataFrame | None = (
            pd.read_parquet(lda_parquet) if lda_parquet.exists() else None
        )
        if self._lda_doc_topics is None:
            log.info("Temporal: LDA artefacts absent — skipping LDA track.")
        self._nmf_doc_topics: pd.DataFrame = pd.read_parquet(
            self.run_dir / "classical/nmf_doc_topics.parquet"
        )

    def _log_year_summary(self) -> None:
        """Log year coverage, papers per year, and low-confidence years."""
        log.info(
            "Year range: %d–%d  |  papers with year: %d/%d  |  "
            "low-confidence years (<=%d papers): %d",
            self.year_min, self.year_max,
            len(self.papers_valid), len(self.papers),
            self.settings.min_papers_per_year,
            len(self.low_confidence_years),
        )
        rows = [(y, int(self.ppy.get(y, 0))) for y in self.all_years]
        log.debug(
            "Papers per year:\n%s",
            "\n".join(f"  {y}: {n}" for y, n in rows),
        )

    # ------------------------------------------------------------------
    # Section A: connectivity tables
    # ------------------------------------------------------------------

    def build_connectivity_table(self, track: str) -> ConnectivityTable:
        """Build a ConnectivityTable for one track.

        For 'cooccurrence': re-uses the Phase 2 table (already in years × themes
        format with % values), re-applies year flagging.
        For 'bertopic', 'lda', 'nmf': computes from doc_topics parquets.
        """
        if track == "cooccurrence":
            return self._build_cooccurrence_ct()
        elif track == "bertopic":
            return self._build_model_ct(self._bt_doc_topics, track, topic_id_col="topic_id",
                                         label_col="topic_label_auto", exclude_outliers=True)
        elif track == "lda":
            return self._build_model_ct(self._lda_doc_topics, track, topic_id_col="topic_id",
                                         label_col="topic_label", exclude_outliers=False)
        elif track == "nmf":
            return self._build_model_ct(self._nmf_doc_topics, track, topic_id_col="topic_id",
                                         label_col="topic_label", exclude_outliers=False)
        else:
            raise ValueError(f"Unknown track: {track}. Choose from: cooccurrence, bertopic, lda, nmf")

    def _build_cooccurrence_ct(self) -> ConnectivityTable:
        """Load the Phase 2 connectivity table directly.

        The Phase 2 table is already year × community with % values.
        We re-derive low-confidence year flagging from our canonical papers.
        """
        ct = self._cooc_ct.copy()
        # Phase 2 stores year as a column, not the index
        ct = ct.set_index("year") if "year" in ct.columns else ct
        ct.index = ct.index.astype(int)

        # Restrict to year range
        ct = ct.loc[ct.index.isin(range(self.year_min, self.year_max + 1))]

        topic_names = list(ct.columns)
        # Cap at top_n_themes_display
        topic_names = self._select_top_topics(ct, topic_names)
        ct = ct[topic_names]

        peak_years = {t: int(ct[t].idxmax()) if ct[t].max() > 0 else self.year_min for t in topic_names}
        first_app = {t: int(ct[ct[t] > 0].index.min()) if (ct[t] > 0).any() else self.year_max for t in topic_names}
        total_prev = {t: float(ct[t].mean()) for t in topic_names}

        return ConnectivityTable(
            track="cooccurrence",
            table=ct,
            low_confidence_years=self.low_confidence_years,
            topic_names=topic_names,
            peak_years=peak_years,
            first_appearance=first_app,
            total_prevalence=total_prev,
        )

    def _build_model_ct(
        self,
        doc_topics: pd.DataFrame,
        track: str,
        topic_id_col: str,
        label_col: str,
        exclude_outliers: bool = False,
    ) -> ConnectivityTable:
        """Build a connectivity table from a doc_topics DataFrame.

        Connectivity(t, y) = papers assigned to topic t in year y
                             / total papers in year y * 100

        For BERTopic only: outlier topic (-1) is excluded from the denominator
        because outlier papers are noise, not assigned to any theme.
        The denominator is always all non-null-year papers in year y (from
        the canonical corpus), regardless of outlier status in the model.
        """
        dt = doc_topics.copy()
        dt["year"] = dt["year"].astype(int)
        dt = dt[dt["year"].between(self.year_min, self.year_max)]

        if exclude_outliers and "is_outlier" in dt.columns:
            dt_model = dt[~dt["is_outlier"]].copy()
        else:
            dt_model = dt.copy()

        # Build topic label map
        topic_labels: dict[int, str] = {}
        for _, row in dt_model.drop_duplicates(subset=[topic_id_col]).iterrows():
            tid = int(row[topic_id_col])
            topic_labels[tid] = str(row[label_col])

        topic_ids = sorted(topic_labels.keys())
        topic_label_list = [topic_labels[t] for t in topic_ids]

        # Compute connectivity per year × topic
        rows: dict[int, dict[str, float]] = {}
        for year in self.all_years:
            n_total = int(self.ppy.get(year, 0))
            if n_total == 0:
                rows[year] = {label: 0.0 for label in topic_label_list}
                continue
            year_docs = dt_model[dt_model["year"] == year]
            row_vals: dict[str, float] = {}
            for tid, label in zip(topic_ids, topic_label_list):
                count = int((year_docs[topic_id_col] == tid).sum())
                row_vals[label] = round(count / n_total * 100, 2)
            rows[year] = row_vals

        table = pd.DataFrame.from_dict(rows, orient="index")
        table.index.name = "year"
        table = table.sort_index()

        # Enforce consistent column ordering (dedup if any label repeated)
        table = table.loc[:, ~table.columns.duplicated()]
        topic_label_list = list(table.columns)

        # Cap at top_n_themes_display
        selected = self._select_top_topics(table, topic_label_list)
        table = table[selected]

        peak_years = {t: int(table[t].idxmax()) if table[t].max() > 0 else self.year_min for t in selected}
        first_app = {t: int(table[table[t] > 0].index.min()) if (table[t] > 0).any() else self.year_max for t in selected}
        total_prev = {t: float(table[t].mean()) for t in selected}

        return ConnectivityTable(
            track=track,
            table=table,
            low_confidence_years=self.low_confidence_years,
            topic_names=selected,
            peak_years=peak_years,
            first_appearance=first_app,
            total_prevalence=total_prev,
        )

    def _select_top_topics(
        self, table: pd.DataFrame, topic_names: list[str]
    ) -> list[str]:
        """Select top N topics by sort_by criterion."""
        n = self.settings.top_n_themes_display
        sort_by = self.settings.sort_by
        if sort_by == "total_prevalence":
            means = table[topic_names].mean()
            return list(means.nlargest(n).index)
        elif sort_by == "peak_year":
            peak = {t: int(table[t].idxmax()) if table[t].max() > 0 else 0 for t in topic_names}
            sorted_topics = sorted(peak.items(), key=lambda x: x[1], reverse=True)
            return [t for t, _ in sorted_topics[:n]]
        elif sort_by == "first_appearance":
            first = {t: int(table[table[t] > 0].index.min()) if (table[t] > 0).any() else 9999 for t in topic_names}
            sorted_topics = sorted(first.items(), key=lambda x: x[1])
            return [t for t, _ in sorted_topics[:n]]
        else:
            return topic_names[:n]

    def build_all_connectivity_tables(self) -> dict[str, ConnectivityTable]:
        """Build connectivity tables for the tracks whose artefacts exist on
        disk. LDA is skipped silently when the production NMF-only pipeline
        was used (no lda_doc_topics.parquet); the other three always run."""
        tracks = ["cooccurrence", "bertopic", "nmf"]
        if self._lda_doc_topics is not None:
            tracks.insert(2, "lda")  # keep historical ordering cooc, bt, lda, nmf
        tables: dict[str, ConnectivityTable] = {}
        for track in tracks:
            log.info("Building connectivity table: %s", track)
            tables[track] = self.build_connectivity_table(track)
        return tables

    # ------------------------------------------------------------------
    # Section B: dynamic BERTopic
    # ------------------------------------------------------------------

    def build_dynamic_bertopic(self, abstracts: list[str], years: list[int]) -> DynamicBERTopicResult:
        """Run BERTopic's topics_over_time() on the corpus.

        Args:
            abstracts: list of abstract texts, parallel with years.
            years: list of publication years (int), parallel with abstracts.
        """
        try:
            from bertopic import BERTopic
        except ImportError as e:
            raise RuntimeError("bertopic not installed") from e

        model_path = self.run_dir / "bertopic/bertopic_model"
        if not model_path.exists():
            raise FileNotFoundError(f"BERTopic model not found: {model_path}")

        log.info("Loading BERTopic model from %s", model_path)
        topic_model = BERTopic.load(str(model_path))

        windows = sorted(self.settings.windows_by_dataset.get(self.dataset or "", []) or self.settings.windows)
        if windows:
            # Explicit windows: each document's timestamp becomes the first year
            # of its window and BERTopic bins on the distinct timestamps
            # (nr_bins=None), so the bins are exactly the configured windows.
            for (a, b), (c, _) in zip(windows, windows[1:]):
                if c != b + 1:
                    raise ValueError(f"dynamic-topic windows must be contiguous: {windows}")
            if min(years) < windows[0][0] or max(years) > windows[-1][1]:
                raise ValueError(f"years {min(years)}-{max(years)} fall outside the windows {windows}")
            starts = [a for a, _ in windows]
            timestamps = [max(a for a in starts if a <= y) for y in years]
            nr_bins = None
            log.info("Running topics_over_time on %d documents, %d explicit windows %s",
                     len(abstracts), len(windows), windows)
        else:
            timestamps, nr_bins = years, self.settings.nr_bins
            log.info("Running topics_over_time on %d documents, nr_bins=%d", len(abstracts), nr_bins)
        tot = topic_model.topics_over_time(
            docs=abstracts,
            timestamps=timestamps,
            global_tuning=self.settings.global_tuning,
            evolution_tuning=self.settings.evolution_tuning,
            nr_bins=nr_bins,
        )

        # Build label map: prefer label_llm, fall back to label_auto
        topic_labels: dict[int, str] = {}
        for tid_str, info in self._bt_keywords.items():
            tid = int(tid_str)
            label = info.get("label_llm") or info.get("label_auto") or f"Topic {tid}"
            topic_labels[tid] = label

        # Derive bin edges from the Timestamp column
        timestamps = sorted(tot["Timestamp"].unique()) if "Timestamp" in tot.columns else []
        bin_edges = [int(ts) for ts in timestamps]

        return DynamicBERTopicResult(
            topics_over_time_df=tot,
            topic_labels=topic_labels,
            nr_bins=len(windows) if windows else self.settings.nr_bins,
            bin_edges=bin_edges,
            windows=[list(w) for w in windows],
        )

    # ------------------------------------------------------------------
    # Section C: LLM temporal analysis
    # ------------------------------------------------------------------

    def build_llm_temporal_analysis(self, extractions: pd.DataFrame) -> LLMTemporalResult:
        """Compute year-by-year LLM-field distributions.

        Returns a placeholder LLMTemporalResult with is_mock=True when the
        extraction was produced by the mock backend.
        """
        # Determine if mock data
        is_mock = self._detect_mock(extractions)
        if is_mock:
            log.warning(
                "LLM extractions are MOCK data. Returning placeholder LLMTemporalResult. "
                "Run Phase 5 with real ANTHROPIC_API_KEY for actual results."
            )
            return self._mock_llm_result()

        valid = extractions.dropna(subset=["year"]).copy()
        valid["year"] = valid["year"].astype(int)
        valid = valid[valid["year"].between(self.year_min, self.year_max)]
        valid = valid[valid["has_extraction"].eq(True)]

        def _pct_by_year(df: pd.DataFrame, col: str, all_cats: list[str]) -> pd.DataFrame:
            """Compute % of papers in each category per year."""
            rows = []
            for yr, grp in df.groupby("year"):
                n = len(grp)
                row: dict[str, Any] = {"year": yr}
                for cat in all_cats:
                    row[cat] = round(100 * (grp[col] == cat).sum() / n, 2)
                rows.append(row)
            return pd.DataFrame(rows).set_index("year").sort_index()

        def _list_field_pct_by_year(df: pd.DataFrame, col: str, all_cats: list[str]) -> pd.DataFrame:
            """For list-valued columns (e.g. flow_dimensions), compute % per year."""

            def _safe_list(v: Any) -> list:
                """Convert cell value to list, handling None, NaN, and numpy arrays."""
                if v is None:
                    return []
                if isinstance(v, float) and pd.isna(v):
                    return []
                return list(v)

            rows = []
            for yr, grp in df.groupby("year"):
                n = len(grp)
                row: dict[str, Any] = {"year": yr}
                for cat in all_cats:
                    count = sum(cat in _safe_list(v) for v in grp[col])
                    row[cat] = round(100 * count / n, 2)
                rows.append(row)
            return pd.DataFrame(rows).set_index("year").sort_index()

        from litsynth.llm.schemas import (
            FlowDimension,
            FlowEngagement,
            LevelOfAnalysis,
            Methodology,
            RelationshipDirection,
        )

        eng_df = _pct_by_year(valid, "flow_engagement", [e.value for e in FlowEngagement])
        meth_df = _pct_by_year(valid, "methodology_str", [m.value for m in Methodology]) \
            if "methodology_str" in valid.columns \
            else _list_field_pct_by_year(valid, "methodology", [m.value for m in Methodology])
        loa_df = _list_field_pct_by_year(valid, "level_of_analysis", [lv.value for lv in LevelOfAnalysis])
        dim_df = _list_field_pct_by_year(valid, "flow_dimensions", [d.value for d in FlowDimension])
        rel_df = _pct_by_year(valid, "relationship_to_focal", [r.value for r in RelationshipDirection])

        # Top 5 domains by count per year
        domain_rows = []
        for yr, grp in valid.groupby("year"):
            top = grp["domain"].value_counts().head(5)
            domain_rows.append({"year": yr, "top_domains": top.to_dict()})
        domain_df = pd.DataFrame(domain_rows).set_index("year")

        conf_series = valid.groupby("year")["extraction_confidence"].mean().sort_index()

        return LLMTemporalResult(
            is_mock=False,
            flow_engagement_by_year=eng_df,
            methodology_by_year=meth_df,
            level_of_analysis_by_year=loa_df,
            flow_dimensions_by_year=dim_df,
            domain_by_year=domain_df,
            relationship_direction_by_year=rel_df,
            mean_confidence_by_year=conf_series,
        )

    def _detect_mock(self, extractions: pd.DataFrame) -> bool:
        """Return True if extraction data is from the mock backend."""
        if extractions is None or len(extractions) == 0:
            return True
        if "extraction_notes" in extractions.columns:
            if extractions["extraction_notes"].str.contains("mock", case=False, na=False).any():
                return True
        if "model" in extractions.columns:
            if extractions["model"].str.startswith("mock:").any():
                return True
        return False

    def _mock_llm_result(self) -> LLMTemporalResult:
        """Return correctly-structured but empty DataFrames for mock data."""
        from litsynth.llm.schemas import (
            FlowDimension,
            FlowEngagement,
            LevelOfAnalysis,
            Methodology,
            RelationshipDirection,
        )
        eng_cols = [e.value for e in FlowEngagement]
        meth_cols = [m.value for m in Methodology]
        loa_cols = [lv.value for lv in LevelOfAnalysis]
        dim_cols = [d.value for d in FlowDimension]
        rel_cols = [r.value for r in RelationshipDirection]
        return LLMTemporalResult(
            is_mock=True,
            flow_engagement_by_year=pd.DataFrame(columns=["year"] + eng_cols).set_index("year"),
            methodology_by_year=pd.DataFrame(columns=["year"] + meth_cols).set_index("year"),
            level_of_analysis_by_year=pd.DataFrame(columns=["year"] + loa_cols).set_index("year"),
            flow_dimensions_by_year=pd.DataFrame(columns=["year"] + dim_cols).set_index("year"),
            domain_by_year=pd.DataFrame(columns=["year", "top_domains"]).set_index("year"),
            relationship_direction_by_year=pd.DataFrame(columns=["year"] + rel_cols).set_index("year"),
            mean_confidence_by_year=pd.Series(dtype=float, name="extraction_confidence"),
        )

    # ------------------------------------------------------------------
    # Section D: cross-track agreement
    # ------------------------------------------------------------------

    def build_cross_track_agreement(
        self, tables: dict[str, ConnectivityTable]
    ) -> CrossTrackAgreement:
        """Compute pairwise Pearson correlation and Gini coefficient per year.

        Correlation: for each year, build a vector of connectivity % across topics
        for track A and track B, then compute Pearson r.  A high r means both
        tracks agree on which themes were dominant in that year.

        Gini: for each year and track, compute Gini coefficient of the connectivity
        vector. High Gini = one theme dominates. Low Gini = themes evenly spread.
        """
        from scipy.stats import pearsonr

        track_names = list(tables.keys())
        # Build aligned year × topic matrices (union of all topics, outer join)
        aligned: dict[str, pd.DataFrame] = {}
        for track, ct in tables.items():
            aligned[track] = ct.table.reindex(self.all_years, fill_value=0.0)

        # Pairwise correlations
        pairs = [
            ("bertopic", "lda"),
            ("bertopic", "nmf"),
            ("bertopic", "cooccurrence"),
            ("lda", "nmf"),
        ]
        pairwise: dict[str, pd.DataFrame] = {}
        for ta, tb in pairs:
            if ta not in aligned or tb not in aligned:
                continue
            key = f"{ta}_vs_{tb}"
            rows = []
            for year in self.all_years:
                if year not in aligned[ta].index or year not in aligned[tb].index:
                    continue
                va = aligned[ta].loc[year].values.astype(float)
                vb = aligned[tb].loc[year].values
                # Align to same length (shorter is zero-padded via reindex)
                min_len = min(len(va), len(vb))
                va = va[:min_len]
                vb = vb[:min_len]
                if va.std() == 0 or vb.std() == 0:
                    r = float("nan")
                else:
                    r, _ = pearsonr(va, vb)
                rows.append({"year": year, "correlation": round(float(r), 4)})
            pairwise[key] = pd.DataFrame(rows)

        # Gini per year per track
        gini_rows = []
        for year in self.all_years:
            row: dict[str, Any] = {"year": year}
            for track in track_names:
                if year in aligned[track].index:
                    vals = aligned[track].loc[year].values.astype(float)
                    row[f"{track}_gini"] = round(_gini(vals), 4)
                else:
                    row[f"{track}_gini"] = float("nan")
            gini_rows.append(row)
        gini_df = pd.DataFrame(gini_rows)

        # Generate agreement summary string
        summary = self._make_agreement_summary(pairwise, gini_df)

        return CrossTrackAgreement(
            pairwise_correlations=pairwise,
            gini_by_year=gini_df,
            agreement_summary=summary,
        )

    def _make_agreement_summary(
        self,
        pairwise: dict[str, pd.DataFrame],
        gini_df: pd.DataFrame,
    ) -> str:
        """Generate a programmatic narrative summary of cross-track agreement."""
        lines = []
        n_years = len(self.all_years)
        for key, df in pairwise.items():
            valid = df.dropna(subset=["correlation"])
            if len(valid) == 0:
                continue
            mean_r = valid["correlation"].mean()
            if mean_r >= 0.7:
                strength = "strong"
            elif mean_r >= 0.4:
                strength = "moderate"
            else:
                strength = "weak"
            peak_agree = valid.loc[valid["correlation"].idxmax(), "year"] if len(valid) > 0 else "N/A"
            peak_disagree = valid.loc[valid["correlation"].idxmin(), "year"] if len(valid) > 0 else "N/A"
            lines.append(
                f"Across {n_years} years, {key.replace('_', ' ')} show mean r={mean_r:.2f}, "
                f"suggesting {strength} agreement on theme dominance patterns. "
                f"Peak agreement: {peak_agree}. Peak disagreement: {peak_disagree}."
            )
        return " | ".join(lines)

    # ------------------------------------------------------------------
    # Wilden-style table
    # ------------------------------------------------------------------

    def build_wilden_table(
        self, table: ConnectivityTable, track: str = "bertopic"
    ) -> pd.DataFrame:
        """Produce a Wilden-style formatted DataFrame for printing/export.

        Format:
          - Rows: years descending (most recent first)
          - Columns: topic names (up to top_n_themes_display)
          - Values: integer connectivity % or "—" for below-threshold
          - Year index: asterisk suffix for low-confidence years
        """
        ct = table.table.copy()
        dp = self.settings.connectivity_decimal_places
        threshold = self.settings.min_connectivity_pct

        # Build display table
        display = ct.loc[:, table.topic_names].copy()

        # Format values
        def fmt(v: float) -> str:
            if v < threshold:
                return "—"
            if dp == 0:
                return str(int(round(v)))
            return str(round(v, dp))

        display = display.map(fmt)

        # Year index with low-confidence asterisk, descending order
        def year_label(y: int) -> str:
            return f"{y}*" if y in table.low_confidence_years else str(y)

        display.index = [year_label(int(y)) for y in display.index]
        display = display.iloc[::-1]  # descending

        return display

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_connectivity_outputs(
        self,
        tables: dict[str, ConnectivityTable],
        output_dir: Path,
    ) -> dict[str, list[Path]]:
        """No-op since 2026-06-21.

        Previously wrote connectivity_<track>.{csv,parquet} and
        wilden_table_<track>.{csv,xlsx} per topic-modeling track. Those
        per-track exports were dropped from the supervisor-facing pipeline:
        the cooccurrence-specific connectivity_table.parquet that the RAG
        track actually reads lives at <run>/cooccurrence/, written by
        litsynth.text_mining.cooccurrence.save_outputs, not here.

        Method signature preserved as a no-op so existing callers don't
        crash; returns an empty dict (no paths written). The in-memory
        `tables` argument is still useful to the caller for visualisation
        if needed — it's just no longer persisted as the cruft we cleaned
        up across runs.
        """
        log.debug(
            "save_connectivity_outputs is a no-op since 2026-06-21 "
            "(per-track connectivity / wilden_table exports were dropped)"
        )
        return {track: [] for track in tables}

    def save_cross_track_outputs(
        self, agreement: CrossTrackAgreement, output_dir: Path
    ) -> list[Path]:
        """No-op since 2026-06-21.

        Previously wrote gini_by_year.csv and cross_track_agreement.json.
        Both were dropped from the supervisor-facing pipeline as part of
        the same cleanup that removed the per-track connectivity exports.
        Signature preserved so existing callers don't crash; returns an
        empty list.
        """
        log.debug(
            "save_cross_track_outputs is a no-op since 2026-06-21 "
            "(gini_by_year + cross_track_agreement exports were dropped)"
        )
        return []

    def save_temporal_metadata(self, output_dir: Path, is_mock: bool) -> Path:
        """Write a temporal_run_metadata.json with config, flags, and year range."""
        meta = {
            "run_id": self.run_id,
            "year_min": self.year_min,
            "year_max": self.year_max,
            "n_papers_with_year": len(self.papers_valid),
            "n_papers_total": len(self.papers),
            "n_low_confidence_years": len(self.low_confidence_years),
            "low_confidence_years": self.low_confidence_years,
            "min_papers_per_year": self.settings.min_papers_per_year,
            "is_mock_llm": is_mock,
            "sort_by": self.settings.sort_by,
            "top_n_themes_display": self.settings.top_n_themes_display,
        }
        p = output_dir / "temporal_run_metadata.json"
        with p.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return p


# =============================================================================
# xlsx formatting helper
# =============================================================================


def _write_wilden_xlsx(
    wilden_df: pd.DataFrame,
    path: Path,
    low_confidence_years: list[int],
) -> None:
    """Write a Wilden-style table with openpyxl formatting.

    - Header row: bold
    - Alternating row colors (very light gray / white)
    - Low-confidence years: italic year label
    - Column widths: auto-fitted
    """
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Connectivity"

    GRAY_FILL = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
    WHITE_FILL = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")

    # Header row
    headers = ["Year"] + list(wilden_df.columns)
    for col_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=h)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center")

    # Data rows
    for row_idx, (year_label, row_data) in enumerate(wilden_df.iterrows(), start=2):
        fill = GRAY_FILL if row_idx % 2 == 0 else WHITE_FILL
        is_lc = str(year_label).rstrip("*") in {str(y) for y in low_confidence_years}
        year_font = Font(italic=True) if is_lc else Font()

        year_cell = ws.cell(row=row_idx, column=1, value=str(year_label))
        year_cell.fill = fill
        year_cell.font = year_font
        year_cell.alignment = Alignment(horizontal="center")

        for col_idx, val in enumerate(row_data, start=2):
            cell = ws.cell(row=row_idx, column=col_idx, value=val)
            cell.fill = fill
            cell.alignment = Alignment(horizontal="center")

    # Auto-fit column widths
    for col_cells in ws.columns:
        max_len = 0
        col_letter = col_cells[0].column_letter
        for cell in col_cells:
            if cell.value:
                max_len = max(max_len, len(str(cell.value)))
        ws.column_dimensions[col_letter].width = min(max_len + 4, 30)

    wb.save(path)
