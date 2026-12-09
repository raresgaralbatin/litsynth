"""Diachronic concept drift — year-windowed PMI shift + LLM narrative.

Tracks, for a small list of supervisor-chosen "central terms" (e.g. ``flow``,
``autotelic``, ``engagement``), three signals per year window:

  1. Self-similarity to the baseline window (first window in which the term
     occurs in at least ``min_baseline_df`` papers — NOT merely the first
     non-empty window; see the 2026-09-03 note in analyze()) and
     to the previous window — measured by cosine of the term's PMI row
     across the shared concept vocabulary.
  2. Top-K neighbors per window with their PMI scores — the actual
     vocabulary that surrounds the term in that period.
  3. A short LLM narrative synthesising (1) and (2) into 1-2 paragraphs.

Year windows are non-overlapping by default (configurable). The PMI row
for a term in a window comes from a fresh per-window co-occurrence matrix
restricted to the existing cooccurrence-track vocabulary — so we measure
how the term's *relationships* shift while holding the vocab constant. This
matches the recommended approach in docs/DIACHRONIC_DRIFT_PLAN.md.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass
class DiachronicSettings:
    """Loaded from config/diachronic.yaml — constructor takes the raw dict."""

    central_terms_by_dataset: dict[str, list[str]] = field(default_factory=dict)
    auto_top_k_central_terms: int = 5
    window_size_years: int = 5
    window_step_years: int = 5
    # Explicit (first_year, last_year) windows, both inclusive; when given
    # they replace the size/step generation (config: windows.explicit).
    explicit_windows: list[tuple[int, int]] = field(default_factory=list)
    # Per-dataset override of explicit_windows (config: windows.explicit_by_dataset).
    explicit_windows_by_dataset: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    # Minimum number of papers containing the term in a window before that
    # window may serve as the baseline. Added 2026-09-03: with the previous
    # rule (first NON-EMPTY window) the baseline for `flow`, `enjoyment`,
    # `immersion` and `customer_experience` on the csik corpus was a window
    # with the term in ONE paper, whose PMI row is noise; every later
    # cosine_to_baseline was 0.000, which reads as "total drift" but means
    # "meaningless anchor".
    min_baseline_df: int = 5
    top_k_neighbors: int = 15
    min_pmi: float = 0.0
    llm_enable: bool = True
    llm_max_tokens: int = 600
    llm_cache_path: Path = Path("data/processed/diachronic_llm_cache.json")

    @classmethod
    def from_yaml(cls, path: Path) -> "DiachronicSettings":
        """Load settings from config/diachronic.yaml."""
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        win = raw.get("windows", {})
        nbr = raw.get("neighbors", {})
        llm = raw.get("llm", {})
        return cls(
            central_terms_by_dataset=raw.get("central_terms", {}),
            auto_top_k_central_terms=int(raw.get("auto_top_k_central_terms", 5)),
            window_size_years=int(win.get("size_years", 5)),
            window_step_years=int(win.get("step_years", 5)),
            explicit_windows=[(int(a), int(b)) for a, b in (win.get("explicit") or [])],
            explicit_windows_by_dataset={
                str(k): [(int(a), int(b)) for a, b in (v or [])]
                for k, v in (win.get("explicit_by_dataset") or {}).items()},
            min_baseline_df=int(win.get("min_baseline_df", 5)),
            top_k_neighbors=int(nbr.get("top_k", 15)),
            min_pmi=float(nbr.get("min_pmi", 0.0)),
            llm_enable=bool(llm.get("enable", True)),
            llm_max_tokens=int(llm.get("max_tokens", 600)),
            llm_cache_path=Path(llm.get("cache_path",
                                        "data/processed/diachronic_llm_cache.json")),
        )


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class DriftResult:
    """Output of DiachronicAnalyzer.analyze()."""

    # term × window grid of (cosine_to_baseline, cosine_to_prev)
    summary: pd.DataFrame
    # long-form: term × window × rank × neighbor × pmi
    neighbors: pd.DataFrame
    # markdown narrative per term (or mock placeholder when no LLM)
    narratives: dict[str, str]
    # provenance for manifest.json
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------

class DiachronicAnalyzer:
    """Year-windowed PMI drift + neighbor evolution + LLM synthesis.

    Inputs are loaded from disk:
      - ``corpus.tokenized_docs``: dict[uid -> list[token]] from preprocessing
      - ``corpus.papers``: list[Paper] with .uid and .year
      - The cooccurrence-track concept vocabulary, read from
        ``<run>/cooccurrence/community_summary.json`` (the union of
        concepts across all communities). Using the existing cooc vocab
        means our drift signal lives in the *same* feature space as the
        Wilden A5 connectivity table — they're directly comparable.

    The analyzer never writes to disk itself; persistence is the caller's
    responsibility via ``save_diachronic_outputs``.
    """

    def __init__(
        self,
        corpus: Any,
        cooc_concepts: list[str],
        settings: DiachronicSettings,
        dataset: str,
    ) -> None:
        self.corpus = corpus
        self.concepts = list(cooc_concepts)
        self.concept_idx: dict[str, int] = {c: i for i, c in enumerate(self.concepts)}
        self.settings = settings
        self.dataset = dataset
        # uid -> set[token] restricted to vocab (fast membership)
        self._uid_concept_set: dict[str, set[str]] = {
            uid: set(tok for tok in tokens if tok in self.concept_idx)
            for uid, tokens in corpus.tokenized_docs.items()
        }
        # uid -> year (skip papers without year)
        self._uid_year: dict[str, int] = {
            p.uid: int(p.year) for p in corpus.papers if p.year is not None
        }
        years = list(self._uid_year.values())
        self.year_min: int = min(years) if years else 0
        self.year_max: int = max(years) if years else 0

    # ------------------------------------------------------------------
    # Central terms
    # ------------------------------------------------------------------

    def resolve_central_terms(self) -> list[str]:
        """Pick the central terms for this dataset.

        Order of precedence:
          1. Dataset-specific list from config (filtered to terms that
             actually exist in the cooc vocab — otherwise we'd get all-zero
             PMI rows that crash the cosine).
          2. Fallback: top-K most frequent concepts in the corpus.
        """
        configured = self.settings.central_terms_by_dataset.get(self.dataset, [])
        kept = [t for t in configured if t in self.concept_idx]
        dropped = [t for t in configured if t not in self.concept_idx]
        if dropped:
            logger.warning(
                "Dropping configured central terms not in cooc vocab: %s",
                dropped,
            )
        if kept:
            return kept

        # Fallback — pick top-K by raw concept frequency.
        freq: Counter[str] = Counter()
        for concepts in self._uid_concept_set.values():
            freq.update(concepts)
        top = [c for c, _ in freq.most_common(self.settings.auto_top_k_central_terms)]
        logger.info(
            "No configured central terms for dataset=%r; auto-picked top %d "
            "by frequency: %s",
            self.dataset, len(top), top,
        )
        return top

    # ------------------------------------------------------------------
    # Year windows
    # ------------------------------------------------------------------

    def build_windows(self) -> list[tuple[int, int]]:
        """Generate (start_year, end_year_exclusive) windows."""
        if self.year_min == 0 or self.year_max == 0:
            return []
        explicit = self.settings.explicit_windows_by_dataset.get(self.dataset) or self.settings.explicit_windows
        if explicit:
            # Config gives inclusive last years; internally the end is exclusive.
            windows = [(a, b + 1) for a, b in explicit]
            if any(a >= b for a, b in windows):
                raise ValueError(f"explicit windows must satisfy first <= last: {windows}")
            return windows
        windows: list[tuple[int, int]] = []
        size = self.settings.window_size_years
        step = self.settings.window_step_years
        start = self.year_min
        while start <= self.year_max:
            end = start + size
            windows.append((start, end))
            start += step
        return windows

    def _papers_in_window(self, start: int, end: int) -> list[str]:
        """uids whose year falls in [start, end)."""
        return [uid for uid, y in self._uid_year.items() if start <= y < end]

    # ------------------------------------------------------------------
    # Window-specific PMI row
    # ------------------------------------------------------------------

    def _pmi_row_for_term(
        self,
        term: str,
        uids: list[str],
    ) -> np.ndarray:
        """PPMI row for ``term`` computed on the given paper subset.

        Co-occurrence is defined at document level: two concepts co-occur
        in a window if they both appear in at least one paper of that
        window. This is the same definition used by the cooc track for
        the full corpus, just restricted to the window's papers.

        Returns a length-|concepts| vector. Concepts that never co-occur
        with ``term`` in this window get 0.0. PPMI clips negative
        log-ratios to 0 (standard practice — negative PMI is noisy).
        """
        n_papers = len(uids)
        if n_papers == 0:
            return np.zeros(len(self.concepts), dtype=np.float32)

        # Count document frequencies + co-occurrence with the target term.
        term_df = 0
        df: Counter[str] = Counter()
        cooc: Counter[str] = Counter()
        for uid in uids:
            concepts = self._uid_concept_set.get(uid, set())
            if not concepts:
                continue
            df.update(concepts)
            if term in concepts:
                term_df += 1
                cooc.update(concepts)

        if term_df == 0:
            return np.zeros(len(self.concepts), dtype=np.float32)

        # PPMI = max(log( p(c, term) / (p(c) * p(term)) ), 0)
        # with p(x) = df(x) / n_papers.
        log_n = math.log(n_papers)
        log_term = math.log(term_df)
        row = np.zeros(len(self.concepts), dtype=np.float32)
        for c, c_co in cooc.items():
            if c == term or c_co == 0:
                continue
            c_df = df[c]
            if c_df == 0:
                continue
            # log( c_co * n / (c_df * term_df) )
            pmi = math.log(c_co) + log_n - math.log(c_df) - log_term
            if pmi > 0:
                row[self.concept_idx[c]] = pmi
        return row

    # ------------------------------------------------------------------
    # Drift over windows
    # ------------------------------------------------------------------

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity; returns NaN if either vector is all-zero."""
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na == 0.0 or nb == 0.0:
            return float("nan")
        return float(np.dot(a, b) / (na * nb))

    def analyze(self) -> DriftResult:
        """Run the full diachronic pipeline.

        Steps:
          1. Resolve central terms (config or auto-pick).
          2. Build year windows.
          3. For each term × window: compute PPMI row + top-K neighbors.
          4. For each term: compute cosine_to_baseline and cosine_to_prev.
          5. Build the long-form neighbors DataFrame.
          6. (Caller invokes LLM separately via ``generate_narratives``.)
        """
        terms = self.resolve_central_terms()
        windows = self.build_windows()
        if not terms or not windows:
            logger.warning(
                "Empty analysis: terms=%d, windows=%d", len(terms), len(windows),
            )
            return DriftResult(
                summary=pd.DataFrame(columns=[
                    "term", "window_start", "window_end", "n_papers",
                    "term_df", "cosine_to_baseline", "cosine_to_prev",
                ]),
                neighbors=pd.DataFrame(columns=[
                    "term", "window_start", "window_end", "rank",
                    "neighbor", "pmi",
                ]),
                narratives={},
                metadata={"n_terms": len(terms), "n_windows": len(windows)},
            )

        summary_rows: list[dict[str, Any]] = []
        neighbors_rows: list[dict[str, Any]] = []

        for term in terms:
            # Cache the PMI vector per window for cosine across windows.
            term_vectors: list[np.ndarray] = []
            baseline_vec: np.ndarray | None = None
            baseline_start: int | None = None   # window that became the anchor

            for w_start, w_end in windows:
                uids = self._papers_in_window(w_start, w_end)
                row = self._pmi_row_for_term(term, uids)
                term_vectors.append(row)
                term_df_in_window = sum(
                    1 for uid in uids
                    if term in self._uid_concept_set.get(uid, set())
                )

                # Top-K neighbors (skip term itself; apply min_pmi).
                if row.any():
                    # argsort descending; mask out the term itself
                    self_idx = self.concept_idx[term]
                    row_masked = row.copy()
                    row_masked[self_idx] = -1.0  # ensure self isn't returned
                    top_idx = np.argsort(-row_masked)[: self.settings.top_k_neighbors]
                    for rank, idx in enumerate(top_idx, start=1):
                        pmi = float(row_masked[idx])
                        if pmi < self.settings.min_pmi or pmi <= 0:
                            break
                        neighbors_rows.append({
                            "term": term,
                            "window_start": w_start,
                            "window_end": w_end,
                            "rank": rank,
                            "neighbor": self.concepts[idx],
                            "pmi": round(pmi, 4),
                        })

                # Cosine signals — baseline = first window where the term
                # occurs in >= min_baseline_df papers (2026-09-03; previously
                # the first non-empty window, which could be a single paper
                # and therefore pure noise). Windows before the anchor get
                # cosine_to_baseline = None. prev = the immediately preceding
                # window's row, unaffected by the anchor rule.
                if (baseline_vec is None and row.any()
                        and term_df_in_window >= self.settings.min_baseline_df):
                    baseline_vec = row
                    baseline_start = w_start
                    cos_baseline = 1.0
                else:
                    cos_baseline = (
                        self._cosine(row, baseline_vec)
                        if baseline_vec is not None else float("nan")
                    )
                cos_prev = (
                    self._cosine(row, term_vectors[-2])
                    if len(term_vectors) > 1 else float("nan")
                )

                summary_rows.append({
                    "term": term,
                    "window_start": w_start,
                    "window_end": w_end,
                    "n_papers": len(uids),
                    "term_df": term_df_in_window,
                    "baseline_window_start": baseline_start,
                    "cosine_to_baseline": round(cos_baseline, 4)
                        if not math.isnan(cos_baseline) else None,
                    "cosine_to_prev": round(cos_prev, 4)
                        if not math.isnan(cos_prev) else None,
                })

        summary_df = pd.DataFrame(summary_rows)
        neighbors_df = pd.DataFrame(neighbors_rows)

        return DriftResult(
            summary=summary_df,
            neighbors=neighbors_df,
            narratives={},  # filled in by generate_narratives() below
            metadata={
                "dataset": self.dataset,
                "n_terms": len(terms),
                "terms": terms,
                "n_windows": len(windows),
                "windows": [list(w) for w in windows],
                "year_range": [self.year_min, self.year_max],
                "n_concepts_in_vocab": len(self.concepts),
                "window_size_years": self.settings.window_size_years,
                "explicit_windows": [list(w) for w in (self.settings.explicit_windows_by_dataset.get(self.dataset)
                                                       or self.settings.explicit_windows)],
                "window_step_years": self.settings.window_step_years,
                "top_k_neighbors": self.settings.top_k_neighbors,
            },
        )

    # ------------------------------------------------------------------
    # LLM narrative
    # ------------------------------------------------------------------

    def generate_narratives(self, result: DriftResult) -> None:
        """Mutate ``result.narratives`` in place — one markdown blob per term.

        Uses ``src.llm.provider.get_llm_provider()`` for provider selection
        (Anthropic / OpenAI / Ollama / mock). Caches by sha256(prompt+model)
        in ``settings.llm_cache_path`` so repeat runs are free.
        """
        terms = result.metadata.get("terms", [])
        if not self.settings.llm_enable or not terms:
            for term in terms:
                result.narratives[term] = (
                    f"# {term}\n\nLLM narrative disabled (llm.enable=false). "
                    "Re-run with llm.enable=true in config/diachronic.yaml.\n"
                )
            return

        # Build cache.
        cache_path = self.settings.llm_cache_path
        cache: dict[str, str] = {}
        if cache_path.exists():
            try:
                cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                logger.warning("Corrupt LLM cache; starting empty.")

        from src.llm.provider import get_llm_provider
        provider = get_llm_provider()
        provider_available = provider.is_available()

        cache_updated = False
        for term in terms:
            prompt = self._build_prompt(term, result)
            key = hashlib.sha256(
                (provider.name + "::" + prompt).encode("utf-8")
            ).hexdigest()[:16]

            if key in cache:
                result.narratives[term] = cache[key]
                continue

            if not provider_available:
                result.narratives[term] = (
                    f"# {term}\n\nMock placeholder — no LLM provider available "
                    f"({provider.name}). Set the relevant credential and re-run.\n"
                )
                continue

            try:
                completion = provider.complete(
                    system=(
                        "You are a careful research synthesist for a "
                        "diachronic literature review. Be concise and "
                        "evidence-grounded; do not invent details."
                    ),
                    user=prompt,
                    max_tokens=self.settings.llm_max_tokens,
                )
            except Exception as exc:  # noqa: BLE001 — log + continue
                logger.warning(
                    "LLM call failed for term=%r: %s — using mock placeholder.",
                    term, exc,
                )
                result.narratives[term] = (
                    f"# {term}\n\nLLM call failed: {exc}. Re-run later.\n"
                )
                continue

            narrative = f"# {term}\n\n{completion.text.strip()}\n"
            cache[key] = narrative
            cache_updated = True
            result.narratives[term] = narrative

        if cache_updated:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    def _build_prompt(self, term: str, result: DriftResult) -> str:
        """Compact human-readable prompt for one term's narrative."""
        per_window_neighbors = (
            result.neighbors[result.neighbors["term"] == term]
            .sort_values(["window_start", "rank"])
            .groupby("window_start")["neighbor"]
            .apply(lambda s: ", ".join(s.head(10)))
            .to_dict()
        )
        per_window_summary = (
            result.summary[result.summary["term"] == term]
            .sort_values("window_start")
            [["window_start", "window_end", "n_papers", "term_df",
              "cosine_to_baseline"]]
            .to_dict(orient="records")
        )

        lines = [
            f"You are a research synthesist. Below are diachronic signals for "
            f"the term \"{term}\" in the literature dataset "
            f"\"{self.dataset}\". Write a 1-2 paragraph synthesis of how its "
            "meaning has evolved across the year windows.",
            "",
            "Per-window self-similarity to the baseline window (PMI cosine; "
            "1.00 = same meaning, lower = drift):",
        ]
        for row in per_window_summary:
            ws, we = row["window_start"], row["window_end"]
            cos = row["cosine_to_baseline"]
            n = row["n_papers"]
            tdf = row["term_df"]
            if cos is None or (isinstance(cos, float) and math.isnan(cos)):
                cos_s = "N/A"
            else:
                cos_s = f"{cos:.2f}"
            lines.append(
                f"  {ws}-{we-1}: cos={cos_s}  (papers={n}, term appears in {tdf})"
            )
        lines.append("")
        lines.append("Per-window top-10 neighbors (PPMI):")
        for ws, neighbors in sorted(per_window_neighbors.items()):
            we = ws + self.settings.window_size_years - 1
            lines.append(f"  {ws}-{we}: {neighbors}")
        lines.append("")
        lines.append(
            "Identify the year window(s) where the meaning shifts most sharply, "
            "and characterize what changed using specific neighbor terms. "
            "Don't repeat the numeric values verbatim — synthesize. Keep to "
            "1-2 paragraphs total. Plain text, no markdown headings."
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_diachronic_outputs(
    result: DriftResult,
    output_dir: Path,
) -> dict[str, Path]:
    """Write the minimal set of supervisor-facing artefacts.

    Files written (essential outputs only — explicitly NOT one-file-per-term):

      drift_summary.csv          term × window × cosine_to_baseline × cosine_to_prev
      neighbors_by_year.csv      term × window × rank × neighbor × pmi
      manifest.json              provenance (terms, windows, vocab size)
      narratives.md              all term narratives concatenated
      viz/drift_timeline.html    single plotly chart — one line per term

    Returns a name -> path map for log-friendly reporting.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    p = output_dir / "drift_summary.csv"
    result.summary.to_csv(p, index=False)
    written["drift_summary"] = p

    p = output_dir / "neighbors_by_year.csv"
    result.neighbors.to_csv(p, index=False)
    written["neighbors_by_year"] = p

    p = output_dir / "manifest.json"
    p.write_text(json.dumps(result.metadata, indent=2), encoding="utf-8")
    written["manifest"] = p

    if result.narratives:
        p = output_dir / "narratives.md"
        body = "\n\n---\n\n".join(result.narratives[t] for t in result.metadata.get("terms", []))
        p.write_text(body, encoding="utf-8")
        written["narratives"] = p

    # Constellation viz — one file per central term.
    # Each file is a grid of year-window panels; each panel shows the
    # central term at the center and its top-K PMI neighbors on a
    # surrounding ring, with edge thickness proportional to PMI strength.
    # Reading the panels left-to-right + top-to-bottom IS the story —
    # "this window flow was close to {x, y}; the next window to {y, z}".
    viz_dir = output_dir / "viz"
    viz_dir.mkdir(exist_ok=True)
    for term in result.metadata.get("terms", []):
        constellation = _build_neighbor_constellation(term, result)
        if constellation is None:
            continue
        p = viz_dir / f"neighbors_constellation_{term}.html"
        constellation.write_html(str(p))
        written[f"viz_constellation_{term}"] = p

    return written


def _build_neighbor_constellation(term: str, result: DriftResult,
                                  top_k: int = 8):
    """Year-windowed neighborhood constellation for one central term.

    Each subplot is a single year window. The central term sits at the
    centre; its top-K PMI neighbors are placed on a ring around it
    (angles equally spaced, starting at 12 o'clock, going clockwise so
    the visual reads like a clock face). Edge thickness encodes PMI
    strength; node radius is constant so weak/strong is communicated by
    the line, not by the marker. Reading the panels in order is the
    diachronic-shift narrative for that term.

    Aesthetic choices:
      - Plotly_white base, soft off-white background per panel for
        depth, dark axis-line-free framing so the eye lands on the ring
      - Halo around the centre marker (two stacked circles) for visual
        anchor without being heavy
      - Edge curvature simulated via slight midpoint offset and a soft
        translucent overlay — adds a gentle 'glow' look without being
        gimmicky
      - Stable colour per neighbor across all panels via a viridis-based
        ordinal palette, so a recurring neighbor reads as the same hue
      - Label text aligned outward (away from centre) so they never
        overlap the central node, with a thin white text outline for
        legibility on top of edges
      - PMI strength annotated under each neighbor label in a muted
        grey so a glance gives both the relationship and its weight

    Returns the plotly Figure, or None when no window has any neighbors.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    sub = result.neighbors[result.neighbors["term"] == term].copy()
    if sub.empty:
        return None
    sub = sub[sub["rank"] <= top_k]
    windows = sorted(sub["window_start"].unique())
    if not windows:
        return None

    n_cols = min(3, len(windows))
    n_rows = (len(windows) + n_cols - 1) // n_cols
    window_size = result.metadata.get("window_size_years", 5)

    # Title each subplot with the window AND the number of papers it
    # represents so the reader can immediately judge sample size.
    subplot_titles = []
    for w in windows:
        n_papers = result.summary[
            (result.summary["term"] == term)
            & (result.summary["window_start"] == w)
        ]["n_papers"].iloc[0] if not result.summary.empty else 0
        subplot_titles.append(
            f"<b>{w}–{w + window_size - 1}</b><br>"
            f"<span style='font-size:11px;color:#888'>"
            f"{int(n_papers)} papers</span>"
        )

    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=subplot_titles,
        vertical_spacing=0.14,
        horizontal_spacing=0.06,
    )

    # Stable viridis-ish palette — perceptually uniform so the same
    # neighbor reads as the same hue across every panel.
    palette = [
        "#5B8FF9", "#5AD8A6", "#5D7092", "#F6BD16", "#E8684A",
        "#6DC8EC", "#9270CA", "#FF9D4D", "#269A99", "#FF99C3",
        "#A5DD7C", "#F6903D", "#3CB6E0", "#945FB9", "#FF6A52",
    ]
    color_for: dict[str, str] = {
        n: palette[i % len(palette)]
        for i, n in enumerate(sub["neighbor"].unique())
    }
    max_pmi_overall = float(sub["pmi"].max()) if not sub.empty else 1.0

    # Center-node visual identity.
    CENTER_COLOR_OUTER = "#1a1a2e"
    CENTER_COLOR_INNER = "#fff"
    CENTER_RADIUS_FACTOR = 0.18  # relative to ring radius
    LABEL_RADIUS_FACTOR = 1.24
    SUBLABEL_RADIUS_FACTOR = 1.40

    for i, w_start in enumerate(windows):
        row = i // n_cols + 1
        col = i % n_cols + 1
        win = sub[sub["window_start"] == w_start].sort_values("rank")
        if win.empty:
            continue

        neighbors = win["neighbor"].tolist()
        pmis = win["pmi"].tolist()
        n_neighbors = len(neighbors)

        # 12-o'clock start, clockwise direction.
        angles = [
            -math.pi / 2 + (2 * math.pi * j) / n_neighbors
            for j in range(n_neighbors)
        ]
        ring_x = [math.cos(a) for a in angles]
        ring_y = [-math.sin(a) for a in angles]  # flip for clockwise

        # Edges — two stacked traces per edge produce a soft 'halo' look:
        # a wider translucent line behind a sharper foreground line.
        for n_name, pmi, rx, ry in zip(neighbors, pmis, ring_x, ring_y):
            line_width = 1.5 + 6.0 * (pmi / max_pmi_overall)
            color = color_for[n_name]
            # Glow
            fig.add_trace(
                go.Scatter(
                    x=[0, rx], y=[0, ry],
                    mode="lines",
                    line=dict(color=color, width=line_width + 3),
                    opacity=0.20,
                    hoverinfo="skip", showlegend=False,
                ),
                row=row, col=col,
            )
            # Foreground
            fig.add_trace(
                go.Scatter(
                    x=[0, rx], y=[0, ry],
                    mode="lines",
                    line=dict(color=color, width=line_width),
                    hoverinfo="skip", showlegend=False,
                ),
                row=row, col=col,
            )

        # Neighbor nodes on the ring.
        fig.add_trace(
            go.Scatter(
                x=ring_x, y=ring_y,
                mode="markers",
                marker=dict(
                    size=18,
                    color=[color_for[n] for n in neighbors],
                    line=dict(color="white", width=2),
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>pmi: %{customdata[1]:.2f}"
                    "<extra></extra>"
                ),
                customdata=list(zip(neighbors, pmis)),
                showlegend=False,
            ),
            row=row, col=col,
        )

        # Neighbor labels (outside the ring), positioned away from centre.
        label_x = [rx * LABEL_RADIUS_FACTOR for rx in ring_x]
        label_y = [ry * LABEL_RADIUS_FACTOR for ry in ring_y]
        fig.add_trace(
            go.Scatter(
                x=label_x, y=label_y,
                mode="text",
                text=[f"<b>{n}</b>" for n in neighbors],
                textfont=dict(size=11, color="#1a1a2e"),
                hoverinfo="skip", showlegend=False,
            ),
            row=row, col=col,
        )
        # PMI sub-labels under each neighbor.
        sub_x = [rx * SUBLABEL_RADIUS_FACTOR for rx in ring_x]
        sub_y = [ry * SUBLABEL_RADIUS_FACTOR for ry in ring_y]
        fig.add_trace(
            go.Scatter(
                x=sub_x, y=sub_y,
                mode="text",
                text=[f"<span style='color:#888'>{p:.2f}</span>" for p in pmis],
                textfont=dict(size=9),
                hoverinfo="skip", showlegend=False,
            ),
            row=row, col=col,
        )

        # Centre node — dark outer + white inner for a 'minted-coin' look.
        for size, color in [
            (44, CENTER_COLOR_OUTER),
            (32, CENTER_COLOR_INNER),
        ]:
            fig.add_trace(
                go.Scatter(
                    x=[0], y=[0],
                    mode="markers",
                    marker=dict(size=size, color=color,
                                line=dict(color=CENTER_COLOR_OUTER, width=2)),
                    hoverinfo="skip", showlegend=False,
                ),
                row=row, col=col,
            )
        # Centre label
        fig.add_trace(
            go.Scatter(
                x=[0], y=[0], mode="text",
                text=[f"<b>{term}</b>"],
                textfont=dict(size=12, color=CENTER_COLOR_OUTER),
                hoverinfo="skip", showlegend=False,
            ),
            row=row, col=col,
        )

        # Axes: tight, no ticks, equal aspect.
        fig.update_xaxes(
            range=[-1.85, 1.85],
            visible=False, scaleanchor=f"y{i+1}", scaleratio=1,
            row=row, col=col,
        )
        fig.update_yaxes(
            range=[-1.55, 1.55],
            visible=False,
            row=row, col=col,
        )

    fig.update_layout(
        title=dict(
            text=(f"<b>Diachronic neighborhood of</b> "
                  f"<b style='color:#1a1a2e'>“{term}”</b>"
                  f"  &nbsp;<span style='color:#888;font-size:13px'>"
                  f"({result.metadata.get('dataset', '?')} corpus, "
                  f"{window_size}-year windows)</span>"),
            x=0.5, xanchor="center",
            font=dict(size=18),
        ),
        template="plotly_white",
        paper_bgcolor="#fafafc",
        plot_bgcolor="#fafafc",
        height=400 * n_rows + 100,
        width=460 * n_cols + 40,
        showlegend=False,
        margin=dict(t=110, l=20, r=20, b=20),
    )
    return fig


def _build_neighbor_rank_flow(result: DriftResult, top_n_per_window: int = 6):
    """Build the per-term neighbor rank-flow chart.

    For each term we show up to ``top_n_per_window`` distinct neighbors
    per window, traced across windows as bump-chart lines. Returns the
    plotly Figure (caller writes it), or None if the neighbors frame is
    empty (e.g. all PMIs collapsed in a degenerate corpus).
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if result.neighbors.empty:
        return None

    terms = result.metadata.get("terms", [])
    if not terms:
        return None

    # Grid: 2 columns, ceil(n_terms / 2) rows. Capped — for >6 terms
    # the user should narrow the central-terms list rather than have us
    # produce a wall of cramped panels.
    n = min(len(terms), 6)
    n_cols = min(2, n)
    n_rows = (n + n_cols - 1) // n_cols

    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=[t for t in terms[:n]],
        shared_xaxes=False,
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    # Stable color palette so the same neighbor stays the same colour
    # across panels — important because a neighbor like "telepresence"
    # often shows up next to multiple central terms and the eye should
    # tie them together at a glance.
    palette_idx: dict[str, int] = {}
    palette = (
        "#1f77b4 #ff7f0e #2ca02c #d62728 #9467bd #8c564b #e377c2 "
        "#7f7f7f #bcbd22 #17becf #aec7e8 #ffbb78 #98df8a #ff9896 "
        "#c5b0d5 #c49c94 #f7b6d2 #c7c7c7 #dbdb8d #9edae5"
    ).split()

    for i, term in enumerate(terms[:n]):
        row = i // n_cols + 1
        col = i % n_cols + 1
        sub = result.neighbors[result.neighbors["term"] == term]
        if sub.empty:
            continue

        # Limit to ranks 1..top_n_per_window per window before drawing
        # so each subplot is readable.
        sub = sub[sub["rank"] <= top_n_per_window]

        # One trace per unique neighbor in this subplot.
        for neighbor in sub["neighbor"].unique():
            n_data = sub[sub["neighbor"] == neighbor].sort_values("window_start")
            if neighbor not in palette_idx:
                palette_idx[neighbor] = len(palette_idx) % len(palette)
            color = palette[palette_idx[neighbor]]
            fig.add_trace(
                go.Scatter(
                    x=n_data["window_start"],
                    y=n_data["rank"],
                    mode="lines+markers+text",
                    name=neighbor,
                    text=n_data["neighbor"],
                    textposition="middle right",
                    textfont=dict(size=9),
                    line=dict(color=color, width=2),
                    marker=dict(color=color, size=7),
                    showlegend=False,  # subplot titles + on-line labels = enough
                    hovertemplate=(
                        f"<b>{neighbor}</b><br>"
                        "window: %{x}<br>rank: %{y}<br>pmi: %{customdata:.2f}"
                        "<extra></extra>"
                    ),
                    customdata=n_data["pmi"],
                ),
                row=row, col=col,
            )

        # Invert y-axis so rank 1 sits at the top — bump-chart convention.
        fig.update_yaxes(
            autorange="reversed",
            tickmode="linear",
            tick0=1,
            dtick=1,
            range=[top_n_per_window + 0.5, 0.5],
            title="rank" if col == 1 else None,
            row=row, col=col,
        )
        fig.update_xaxes(title="window start year" if row == n_rows else None,
                         row=row, col=col)

    fig.update_layout(
        title=(f"Diachronic neighbor rank-flow "
               f"({result.metadata.get('dataset', '?')}) — "
               f"top {top_n_per_window} PMI neighbors per window"),
        template="plotly_white",
        height=300 * n_rows + 80,
    )
    return fig


# ---------------------------------------------------------------------------
# Helpers for loading the cooc vocab from disk
# ---------------------------------------------------------------------------

def load_cooc_concepts(cooc_dir: Path) -> list[str]:
    """Read the concept vocabulary from <run>/cooccurrence/community_summary.json.

    The cooc track stores all concepts grouped by community. We flatten
    those into a single ordered list (preserving community order for
    deterministic concept_idx assignment across runs).

    Schema handling: the file is either a top-level list of community
    dicts (current format) or a dict with a ``communities`` key (legacy);
    we support both. Per-community concept lists are read from either
    ``top_concepts`` (current) or ``concepts`` (legacy).

    Since 2026-09-08 the full concept network is preferred when present
    (``concept_network.json``, every node of the co-occurrence graph, ~170
    concepts after the concept stop list). The community summary only lists
    the top-N concepts per community, which on corpus v3/v4 silently dropped
    configured central terms such as ``enjoyment`` and ``immersion``.
    """
    net = cooc_dir / "concept_network.json"
    if net.exists():
        g = json.loads(net.read_text(encoding="utf-8"))
        ids = [str(n.get("id") or n.get("concept") or "") for n in g.get("nodes", [])]
        ids = sorted(i for i in ids if i)
        if ids:
            return ids
    p = cooc_dir / "community_summary.json"
    if not p.exists():
        raise FileNotFoundError(
            f"Diachronic analysis needs the cooc-track vocab; expected at "
            f"{p}. Run the cooccurrence track first."
        )
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        communities = raw
    elif isinstance(raw, dict):
        communities = raw.get("communities", [])
    else:
        communities = []

    concepts: list[str] = []
    seen: set[str] = set()
    for c in communities:
        # Try current key first, then legacy.
        per_comm = c.get("top_concepts") or c.get("concepts") or []
        for tok in per_comm:
            if tok not in seen:
                seen.add(tok)
                concepts.append(tok)
    return concepts
