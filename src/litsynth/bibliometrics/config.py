"""Configuration of the bibliometric analysis (config/bibliometrics/<dataset>.yaml).

Field names follow the original notebook's ``Config`` dataclass. Three things moved
since: the input comes from the dataset registry as ``Paper`` records (so the
notebook's column names are gone), and the theme vocabulary and label overrides
moved in.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from litsynth.paths import CONFIG_DIR, resolve


class Period(BaseModel):
    """A time window with its own network thresholds.

    Thresholds are on RAW counts (shared references, co-citations), followed by an
    iterative k-core on node degree; see ``networks.build_analyzed_network``. They are
    chosen per window with ``litsynth.bibliometrics.diagnostics.diagnose_thresholds``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    start: int
    end: int
    min_shared_refs: int
    min_node_degree: int
    min_cocitations: int
    min_cocit_node_degree: int


class ThemeSettings(BaseModel):
    """TF-IDF cluster labels: top words of each cluster's titles and abstracts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_words: int = 3
    max_df: float = 0.8
    max_features: int = 1000
    # Added to sklearn's English stop words. Domain words that every cluster shares
    # (for the flow corpus: "flow" itself) belong here, or they label every cluster.
    extra_stop_words: tuple[str, ...] = ()


class LabelOverrides(BaseModel):
    """Manual display labels: generated label → label to show (spacing and case ignored).

    Display only: node ids, clusters, edges and every computed value stay untouched.
    A paper override may target its citation ("Perry-Smith et al. (2003)") or its full title.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    papers: dict[str, str] = Field(default_factory=dict)
    clusters: dict[str, str] = Field(default_factory=dict)


class RawColumns(BaseModel):
    """Source columns for the two fields the ``Paper`` schema does not carry.

    They are read from ``Paper.raw`` (the source row). Leaving one out leaves the
    field out: without ``journal`` the cluster profiles have no Top_Journals column,
    without ``record_id`` the node index has an empty EID column. Declared per study
    because the names are those of the source format (Scopus: "Source title", "EID").
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    journal: str | None = None
    record_id: str | None = None


class BibliometricsConfig(BaseModel):
    """All parameters of one bibliometric run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    raw_columns: RawColumns = RawColumns()

    # Community detection (Leiden, RBConfiguration) and layout.
    resolution: float = 0.9
    seed: int = 42

    time_periods: tuple[Period, ...]

    # Reference parsing and co-citation key deduplication.
    title_max_len: int = 150        # reference-key titles are cut here (~98% fit)
    enable_dedup: bool = True       # merge near-identical cited works (rapidfuzz)
    dedup_threshold: int = 85       # token_sort_ratio needed to merge two keys

    # Internal citation matching for main path analysis: Scopus records the
    # online-first year for some references and the issue year for others.
    citation_year_tolerance: int = 1

    # Rescale edge weights to the cosine w_ij / sqrt(w_ii * w_jj) (Salton); the
    # thresholds still gate on the raw counts.
    normalize_weights: bool = True

    themes: ThemeSettings = ThemeSettings()
    label_overrides: LabelOverrides = LabelOverrides()


def load_bibliometrics_config(path: Path) -> BibliometricsConfig:
    """Parse and validate a bibliometric config YAML."""
    raw = yaml.safe_load(resolve(path).read_text(encoding="utf-8"))
    return BibliometricsConfig.model_validate(raw)


def default_config_path(dataset: str) -> Path:
    """config/bibliometrics/<dataset>.yaml."""
    return CONFIG_DIR / "bibliometrics" / f"{dataset}.yaml"
