"""Co-occurrence analysis — Leximancer replication (Track A).

Methodology:
  Replicates the text-mining approach of Wilden et al. (2018), who used Leximancer
  (a black-box Bayesian co-occurrence tool) to extract themes from citing-article
  abstracts. Our implementation makes every step transparent and reproducible.

Pipeline:
  1. ConceptExtractor: raw abstract → spaCy noun chunks → concept vocab →
     sliding-window co-occurrence matrix → PMI weighting → NetworkX graph
  2. ConceptClustering: graph → Louvain community detection →
     per-year connectivity table (replicating Wilden Appendix A5) →
     community summaries
  3. save_outputs(): GEXF, JSON, CSV, Parquet, HTML, PNG

Reference:
  Wilden, R., Hohberger, J., Devinney, T. M., & Lavie, D. (2018). "Revisiting
  James March (1991): Whither Exploration and Exploitation?" SSRN 3266456
  (Online Appendix A2 — Leximancer procedure; A5 — theme connectivity table).
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pydantic import BaseModel, ConfigDict

from litsynth.ordering import platform_stable

if TYPE_CHECKING:
    from litsynth.config import Settings
    from litsynth.ingestion.base import ProcessedCorpus

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration schema
# ---------------------------------------------------------------------------


class CooccurrenceSettings(BaseModel):
    """Validated hyperparameters for the co-occurrence pipeline.

    Loaded from config/models/<study>/cooccurrence.yaml via model_validate().
    extra='forbid' catches typos in the YAML keys immediately.
    """

    model_config = ConfigDict(extra="forbid")

    window_size: int = 5

    # Frequency floors scale with corpus size. The effective floor used at
    # runtime is `max(absolute_floor, int(n_docs * pct))` — the absolute floor
    # guarantees statistically reliable PMI on small corpora, the percentage
    # prevents large corpora from being flooded with weakly-evidenced concepts.
    # Setting *_pct to 0 disables the corpus-proportional component (legacy mode).
    min_concept_freq: int = 4              # absolute floor (small-corpus)
    min_concept_freq_pct: float = 0.002    # 0.2% of corpus (kicks in around 2,000+ docs)
    min_edge_weight: int = 3               # absolute floor
    min_edge_weight_pct: float = 0.001     # 0.1% of corpus

    min_pmi: float = 0.0
    # Hard cap for graph readability — kept as an absolute (not corpus-proportional)
    # because what makes a network readable doesn't grow with corpus size.
    max_concepts: int = 200
    top_n_per_community: int = 10
    louvain_resolution: float = 1.0

    # Apply config/stopwords/flow/concept_stoplist.txt after noun-phrase
    # extraction. Generic network hubs ("work", "time", "participant", …)
    # that flatten modularity but are still content for the topic models —
    # hence NOT in the global stop list. Production adopted this on
    # 2026-09-03 (the `clean_v3` variant treatment). Path comes from
    # settings.paths.concept_stoplist and is digested into run_id.
    apply_concept_stoplist: bool = False

    # "louvain": python-louvain, matches the reference study (default).
    # "leiden":  leidenalg (Traag, Waltman & van Eck 2019) as the main partition.
    # "both":    Louvain main partition + a Leiden partition saved to
    #            leiden_comparison.json with the ARI between the two.
    community_algorithm: Literal["louvain", "leiden", "both"] = "louvain"
    # Which of the two is the MAIN partition when community_algorithm == "both".
    # Default "louvain" keeps the semantics of runs made before 2026-09-08;
    # "leiden" makes Leiden the reported partition and Louvain the comparison.
    main_algorithm: Literal["louvain", "leiden"] = "louvain"
    # How the reported Leiden partition is chosen (main_algorithm == "leiden").
    #   seed   — the single run at settings.reproducibility.random_seed.
    #   medoid — run the base seed plus n_partition_seeds further seeds and
    #            report the partition with the highest mean Adjusted Rand
    #            Index to all the others: the most representative draw from
    #            the distribution the seed induces (Good, de Montjoye & Clauset
    #            2010 on modularity degeneracy). The stability statistics are
    #            computed over the same runs. Since 2026-09-08.
    partition_selection: Literal["seed", "medoid"] = "seed"
    n_partition_seeds: int = 20

    # Period windows [[start, end], ...] (inclusive years) for a coarse
    # connectivity table matching the citation side's periodisation, so the
    # two views can be shown on one time axis. Empty = skipped. Filled in
    # once the teammate's window boundaries are known (2026-09-03).
    period_windows: list[list[int]] = []


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class CooccurrenceResult:
    """Output of the full co-occurrence pipeline.

    Carries the graph, partition, community metadata, the second-order
    similarity matrix, and the connectivity table. Plain dataclass — no
    validation overhead for internal intermediate data.
    """

    graph: nx.Graph                             # full PMI-weighted concept graph (PPMI ≥ 0)
    partition: dict[str, int]                   # concept → community_id
    community_names: dict[int, str]             # community_id → display name (top node)
    connectivity_df: pd.DataFrame               # rows=years, cols=community names, vals=%
    community_summaries: list[dict[str, Any]]   # per-community stats + top concepts
    run_id: str
    output_dir: Path = field(default_factory=lambda: Path("."))
    # Second-order (paradigmatic) similarity, computed once and reused by
    # summaries, pyvis tooltips, and the concept-neighbours CSV.
    cosine_matrix: Any = None                   # np.ndarray (n_concepts, n_concepts) or None
    cosine_concepts: list[str] = field(default_factory=list)
    # Louvain stability bootstrap, populated by ConceptClustering.cluster().
    stability: dict[str, Any] = field(default_factory=dict)
    # Leiden comparison (community_algorithm == "both"): partition, modularity,
    # ARI against the main partition, per-community top concepts.
    leiden: dict[str, Any] = field(default_factory=dict)
    # Connectivity aggregated to config.period_windows (None when no windows).
    connectivity_windows_df: pd.DataFrame | None = None


# ---------------------------------------------------------------------------
# ConceptExtractor
# ---------------------------------------------------------------------------


class ConceptExtractor:
    """Extracts concept vocabulary from abstracts and builds a PMI-weighted graph.

    Step 1 — noun phrase extraction (spaCy noun chunks on raw abstracts).
    Step 2 — co-occurrence matrix (sliding window over tokenized_docs sequences).
    Step 3 — PMI weighting (positive PMI only by default).
    Step 4 — NetworkX graph construction.
    """

    def __init__(self, cooc_config: dict[str, Any], settings: Settings) -> None:
        """Initialise with raw config dict and global settings.

        Args:
            cooc_config: Parsed content of config/models/<study>/cooccurrence.yaml.
            settings: Global Settings (paths, spaCy model names, seed).
        """
        self.config = CooccurrenceSettings.model_validate(cooc_config)
        self.settings = settings
        self._nlp: Any | None = None  # lazy-loaded spaCy model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, corpus: ProcessedCorpus) -> nx.Graph:
        """Run the full extraction pipeline and return a concept graph.

        Args:
            corpus: ProcessedCorpus from the preprocessing pipeline.

        Returns:
            Undirected weighted NetworkX graph. Nodes are concept strings.
            Edges carry pmi_score and raw_count attributes.
        """
        cfg = self.config

        # Resolve effective frequency floors from absolute + percentage of corpus.
        # Stash them on self so the PMI step (which only sees cfg) picks them up.
        n_docs = len(corpus.papers)
        self._eff_min_concept_freq = max(
            cfg.min_concept_freq, int(n_docs * cfg.min_concept_freq_pct)
        )
        self._eff_min_edge_weight = max(
            cfg.min_edge_weight, int(n_docs * cfg.min_edge_weight_pct)
        )
        logger.info(
            "Effective floors for n_docs=%d: min_concept_freq=%d "
            "(max of abs=%d, %.1f%%=%d), min_edge_weight=%d "
            "(max of abs=%d, %.1f%%=%d)",
            n_docs,
            self._eff_min_concept_freq, cfg.min_concept_freq,
            cfg.min_concept_freq_pct * 100, int(n_docs * cfg.min_concept_freq_pct),
            self._eff_min_edge_weight, cfg.min_edge_weight,
            cfg.min_edge_weight_pct * 100, int(n_docs * cfg.min_edge_weight_pct),
        )

        # Step 1 — extract noun phrase concepts from raw abstracts
        logger.info(
            "Step 1: extracting noun phrase concepts from %d abstracts…",
            n_docs,
        )
        concept_doc_freq = self._extract_noun_phrases(corpus)
        logger.info(
            "  %d candidate noun phrases before frequency filter.",
            len(concept_doc_freq),
        )

        # Step 1b — concept-level stop list (co-occurrence track only).
        # A concept is dropped if it IS a part-entry, CONTAINS a part-entry
        # as an underscore-separated component ("participant_observation"),
        # or equals an exact-entry ("=academic" drops "academic" but keeps
        # "academic_performance"). Ported from the clean_v3 variant filter.
        parts, exact = self._load_concept_stoplist()
        if parts or exact:
            n_before = len(concept_doc_freq)
            concept_doc_freq = {
                c: f for c, f in concept_doc_freq.items()
                if c not in exact
                and c not in parts
                and not any(p in parts for p in c.split("_"))
            }
            logger.info(
                "  concept stoplist (%s): dropped %d concepts (%d → %d).",
                self.settings.paths.concept_stoplist,
                n_before - len(concept_doc_freq), n_before, len(concept_doc_freq),
            )

        # Filter by minimum document frequency (effective floor — corpus-aware)
        concept_doc_freq = {
            c: f for c, f in concept_doc_freq.items()
            if f >= self._eff_min_concept_freq
        }
        logger.info(
            "  %d concepts after min_concept_freq=%d filter.",
            len(concept_doc_freq),
            self._eff_min_concept_freq,
        )

        # Cap to top-N by document frequency
        if len(concept_doc_freq) > cfg.max_concepts:
            top_pairs = sorted(
                concept_doc_freq.items(), key=lambda x: x[1], reverse=True
            )[: cfg.max_concepts]
            concept_doc_freq = dict(top_pairs)
        logger.info(
            "  %d concepts after max_concepts=%d cap.",
            len(concept_doc_freq),
            cfg.max_concepts,
        )

        if not concept_doc_freq:
            raise ValueError(
                "No concepts survived frequency filtering. "
                "Try lowering min_concept_freq or min_edge_weight in cooccurrence.yaml."
            )

        concept_list = sorted(concept_doc_freq.keys())  # deterministic ordering
        concept_idx = {c: i for i, c in enumerate(concept_list)}
        n = len(concept_list)
        concept_vocab_set = set(concept_list)

        # Step 2 — co-occurrence matrix (sliding window)
        logger.info(
            "Step 2: building co-occurrence matrix for %d concepts (window=%d)…",
            n,
            cfg.window_size,
        )
        # lil_matrix is efficient for random element insertion during construction
        cooc_matrix = sp.lil_matrix((n, n), dtype=np.float64)
        # Also track per-concept total token counts (for PMI marginals)
        token_counts: Counter[str] = Counter()

        for uid, tokens in corpus.tokenized_docs.items():
            # Filter token sequence to concepts only
            concept_seq = [t for t in tokens if t in concept_vocab_set]
            if not concept_seq:
                continue
            # Count marginal occurrences
            token_counts.update(concept_seq)
            # Sliding window: for each focal token at position i,
            # pair it with all tokens within [i-window_size, i+window_size]
            seq_len = len(concept_seq)
            for i, focal in enumerate(concept_seq):
                fi = concept_idx[focal]
                left = max(0, i - cfg.window_size)
                right = min(seq_len, i + cfg.window_size + 1)
                for j in range(left, right):
                    if j == i:
                        continue  # skip self-pairs
                    ctx = concept_seq[j]
                    ci = concept_idx[ctx]
                    cooc_matrix[fi, ci] += 1.0

        # Convert to CSR for efficient arithmetic
        cooc_csr = cooc_matrix.tocsr()
        total_pairs = cooc_csr.sum()
        nnz = cooc_csr.nnz
        mean_count = float(cooc_csr.data.mean()) if nnz > 0 else 0.0
        logger.info(
            "  Co-occurrence matrix shape=%s, non-zero entries=%d, mean count=%.2f.",
            cooc_csr.shape,
            nnz,
            mean_count,
        )

        # Step 3 — PMI weighting (uses effective min_edge_weight resolved at extract() start)
        logger.info(
            "Step 3: computing PMI weights (min_pmi=%.2f, min_edge_weight=%d)…",
            cfg.min_pmi,
            self._eff_min_edge_weight,
        )
        total_tokens = sum(token_counts.values())
        # Convert to dense for PMI computation (n ≤ 300, so ≤ 720 KB)
        cooc_dense = cooc_csr.toarray()
        pmi_matrix = self._compute_pmi(
            cooc_dense, concept_list, token_counts, total_tokens, total_pairs, cfg
        )
        edge_count = np.count_nonzero(pmi_matrix)
        logger.info("  %d edges after PMI filtering.", edge_count // 2)  # symmetric, halve

        # Step 4 — NetworkX graph
        logger.info("Step 4: building NetworkX graph…")
        graph = self._build_graph(
            pmi_matrix, concept_list, concept_doc_freq, token_counts, raw_cooc=cooc_dense
        )
        density = nx.density(graph)
        logger.info(
            "  Graph: %d nodes, %d edges, density=%.4f.",
            graph.number_of_nodes(),
            graph.number_of_edges(),
            density,
        )

        return graph

    # ------------------------------------------------------------------
    # Step 1b — concept-level stop list
    # ------------------------------------------------------------------

    def _load_concept_stoplist(self) -> tuple[set[str], set[str]]:
        """Return (part_entries, exact_entries) from settings.paths.concept_stoplist.

        Empty sets when ``apply_concept_stoplist`` is False. Raises if the
        config asks for the list but the file is missing (fail loudly —
        silently running without it would change results without a trace).
        File format is documented in the file header: plain line = part
        match, ``=entry`` = exact match, ``#`` = comment.
        """
        if not self.config.apply_concept_stoplist:
            return set(), set()
        path = self.settings.paths.concept_stoplist
        if not path.exists():
            raise FileNotFoundError(
                f"apply_concept_stoplist=true but {path} does not exist."
            )
        parts: set[str] = set()
        exact: set[str] = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("="):
                exact.add(s[1:].strip().lower())
            else:
                parts.add(s.lower())
        return parts, exact

    # ------------------------------------------------------------------
    # Step 1 — noun phrase extraction
    # ------------------------------------------------------------------

    def _extract_noun_phrases(self, corpus: ProcessedCorpus) -> dict[str, int]:
        """Extract noun phrase concepts from raw paper abstracts.

        Uses spaCy noun_chunks on each paper's title+abstract text.
        Each chunk is lemmatized, lowercased, and multi-word tokens are joined
        with underscores (e.g. "challenge skill" → "challenge_skill").
        Document frequency counts how many papers contain each concept.

        This matches the Leximancer approach: noun phrases are the unit of
        analysis, not individual tokens. Single-word concepts are included too
        (e.g. "flow", "motivation").

        Returns:
            dict mapping concept string → number of documents containing it.
        """
        nlp = self.nlp
        concept_sets: list[set[str]] = []  # one set per paper (for doc freq counting)

        # Build text per paper — skip papers with no text
        texts = []
        for paper in corpus.papers:
            parts = []
            if paper.title:
                parts.append(paper.title)
            if paper.abstract:
                parts.append(paper.abstract)
            texts.append(" ".join(parts) if parts else "")

        # Batch spaCy processing for efficiency
        concept_vocab_in_corpus = set(corpus.vocab)  # pre-build for fast lookup
        batch_size = self.settings.preprocessing.batch_size

        for doc in nlp.pipe(texts, batch_size=batch_size):
            doc_concepts: set[str] = set()
            for chunk in doc.noun_chunks:
                # Lemmatize each token in the chunk, lowercase, join with underscore
                lemmas = [token.lemma_.lower() for token in chunk if token.lemma_.strip()]
                if not lemmas:
                    continue
                # Underscore-joined form handles both single and multi-word correctly
                concept = "_".join(lemmas)
                if concept in concept_vocab_in_corpus:
                    doc_concepts.add(concept)
            concept_sets.append(doc_concepts)

        # Compute document frequency: count docs containing each concept
        doc_freq: Counter[str] = Counter()
        for doc_concepts in concept_sets:
            doc_freq.update(doc_concepts)

        return dict(doc_freq)

    # ------------------------------------------------------------------
    # Step 3 — PMI computation
    # ------------------------------------------------------------------

    def _compute_pmi(
        self,
        cooc_dense: np.ndarray,
        concept_list: list[str],
        token_counts: Counter,
        total_tokens: int,
        total_pairs: float,
        cfg: CooccurrenceSettings,
    ) -> np.ndarray:
        """Compute the PPMI matrix from the raw co-occurrence matrix.

        We compute Pointwise Mutual Information then keep only positive values
        (PMI ≥ min_pmi, default 0.0). Clipping negatives at 0 is the standard
        PPMI weighting recommended in Jurafsky & Martin (2025, Ch. 5) as the
        baseline for sparse semantic vectors. The values stored in the output
        matrix are therefore non-negative PMI = PPMI.

        PMI formula (Church & Hanks 1990):
          PMI(a, b) = log2( P(a,b) / (P(a) * P(b)) )

        Where:
          P(a,b) = count(a,b) / total_pairs          — joint probability
          P(a)   = count(a)   / total_tokens          — marginal probability of a
          P(b)   = count(b)   / total_tokens          — marginal probability of b
          total_pairs = sum of all co-occurrence counts (normalising constant)

        Edges are dropped if:
          - raw count < min_edge_weight  (avoids log(0) and unreliable estimates)
          - computed PMI < min_pmi       (keeps only above-chance co-occurrences)

        The result is a symmetric dense matrix (concepts are few, ≤200).

        Args:
            cooc_dense: Symmetric raw co-occurrence matrix (dense, float64).
            concept_list: Ordered list of concept strings.
            token_counts: Per-concept total occurrence count.
            total_tokens: Sum of all concept occurrence counts.
            total_pairs: Sum of all co-occurrence pair counts.
            cfg: Cooccurrence configuration.

        Returns:
            Dense float64 numpy array of shape (n, n) with PMI values.
            Non-qualifying entries are 0.0.
        """
        n = len(concept_list)
        pmi = np.zeros((n, n), dtype=np.float64)

        if total_pairs == 0 or total_tokens == 0:
            return pmi  # empty corpus edge case

        eff_min_edge_weight = self._eff_min_edge_weight  # corpus-aware floor
        for i in range(n):
            for j in range(i + 1, n):  # upper triangle only; symmetrise at end
                count_ij = cooc_dense[i, j]
                if count_ij < eff_min_edge_weight:
                    continue  # skip low-count pairs — PMI would be unreliable

                # Marginal counts (how often each concept appears as any token)
                count_i = token_counts[concept_list[i]]
                count_j = token_counts[concept_list[j]]
                if count_i == 0 or count_j == 0:
                    continue

                # Joint probability and marginals
                p_ij = count_ij / total_pairs   # P(a,b)
                p_i = count_i / total_tokens    # P(a)
                p_j = count_j / total_tokens    # P(b)

                # PMI = log2(P(a,b) / (P(a) * P(b)))
                ratio = p_ij / (p_i * p_j)
                if ratio <= 0:
                    continue  # should not happen given count checks, but guard
                pmi_val = math.log2(ratio)

                if pmi_val < cfg.min_pmi:
                    continue  # drop below-chance pairs

                # Symmetric: PMI(a,b) == PMI(b,a)
                pmi[i, j] = pmi_val
                pmi[j, i] = pmi_val

        return pmi

    # ------------------------------------------------------------------
    # Step 4 — graph construction
    # ------------------------------------------------------------------

    def _build_graph(
        self,
        pmi_matrix: np.ndarray,
        concept_list: list[str],
        concept_doc_freq: dict[str, int],
        token_counts: Counter,
        raw_cooc: np.ndarray | None = None,
    ) -> nx.Graph:
        """Build an undirected weighted NetworkX graph from the PMI matrix.

        Node attributes:
          - concept: the concept string
          - document_frequency: number of papers containing this concept
          - total_count: total occurrences across all documents

        Edge attributes:
          - pmi_score: the PMI weight (higher = stronger co-occurrence)
          - raw_count: raw co-occurrence count (from the sliding window)

        Args:
            pmi_matrix: Symmetric (n,n) PMI matrix. Zero entries = no edge.
            concept_list: Ordered concept strings (index → concept).
            concept_doc_freq: concept → document frequency.
            token_counts: concept → total token count.
            raw_cooc: Optional (n,n) raw co-occurrence count matrix.

        Returns:
            Undirected NetworkX Graph.
        """
        G = nx.Graph()

        # Add nodes with attributes
        for concept in concept_list:
            G.add_node(
                concept,
                concept=concept,
                document_frequency=concept_doc_freq.get(concept, 0),
                total_count=token_counts[concept],
            )

        # Add edges (upper triangle only — undirected graph)
        n = len(concept_list)
        for i in range(n):
            for j in range(i + 1, n):
                pmi_val = pmi_matrix[i, j]
                if pmi_val > 0:
                    rc = int(raw_cooc[i, j]) if raw_cooc is not None else 0
                    G.add_edge(
                        concept_list[i],
                        concept_list[j],
                        pmi_score=float(pmi_val),
                        raw_count=rc,
                    )

        return G

    # ------------------------------------------------------------------
    # spaCy loader (same pattern as Preprocessor)
    # ------------------------------------------------------------------

    @property
    def nlp(self) -> Any:
        """Lazy-load spaCy model on first access."""
        if self._nlp is None:
            self._nlp = self._load_nlp()
        return self._nlp

    def _load_nlp(self) -> Any:
        """Load the spaCy model this run is identified by.

        Chosen by litsynth.config.resolve_spacy_model, like the preprocessing
        model and the run_id digest (see Preprocessor._load_nlp). An installed
        model that fails to load raises instead of falling through.
        Parser is kept enabled — spaCy requires the dep parser for noun_chunks.
        Only NER is disabled (unused here and expensive to run).
        """
        import spacy

        from litsynth.config import resolve_spacy_model

        prep = self.settings.preprocessing
        name = resolve_spacy_model(prep)
        if name is None:
            candidates = [prep.spacy_model, *prep.spacy_fallback_models]
            raise RuntimeError(
                f"No spaCy model available. Tried: {candidates}\n"
                f"Install one with: python -m spacy download {prep.spacy_model}"
            )
        if name != prep.spacy_model:
            logger.warning("spaCy model %r not installed, using fallback: %s",
                           prep.spacy_model, name)
        # Parser must stay enabled: noun_chunks depends on dependency parse.
        model = spacy.load(name, disable=["ner"])
        logger.info("Loaded spaCy model: %s", name)
        return model


# ---------------------------------------------------------------------------
# ConceptClustering
# ---------------------------------------------------------------------------


class ConceptClustering:
    """Applies Louvain community detection and computes connectivity scores.

    Step 1 — Louvain community detection on the PMI-weighted graph.
    Step 2 — Per-year connectivity scoring (Wilden Appendix A5 replication).
    Step 3 — Community summary generation.
    """

    def __init__(self, cooc_config: dict[str, Any], settings: Settings) -> None:
        """Initialise with raw config dict and global settings."""
        self.config = CooccurrenceSettings.model_validate(cooc_config)
        self.settings = settings

    def cluster(
        self,
        graph: nx.Graph,
        corpus: ProcessedCorpus,
        run_id: str,
        output_dir: Path,
    ) -> CooccurrenceResult:
        """Run community detection and produce connectivity table.

        Args:
            graph: PMI-weighted concept graph from ConceptExtractor.
            corpus: ProcessedCorpus (needed for year data and tokenized_docs).
            run_id: Run identifier for the result.
            output_dir: Where to save outputs (data/outputs/{run_id}/cooccurrence/).

        Returns:
            CooccurrenceResult with all outputs.
        """
        # Step 1 — community detection (Louvain by default; see
        # CooccurrenceSettings.community_algorithm).
        algo = self.config.community_algorithm
        seed = self.settings.reproducibility.random_seed
        # Main partition: Leiden when requested outright, or when "both" is
        # configured with main_algorithm == "leiden" (since 2026-09-08).
        main_is_leiden = algo == "leiden" or (
            algo == "both" and self.config.main_algorithm == "leiden"
        )
        leiden_candidates: dict[str, Any] | None = None
        if main_is_leiden:
            if self.config.partition_selection == "medoid":
                logger.info(
                    "Step 1 (clustering): Leiden at %d seeds, reporting the medoid partition…",
                    self.config.n_partition_seeds + 1,
                )
                partition, leiden_candidates = self._medoid_leiden_partition(graph, seed)
            else:
                logger.info("Step 1 (clustering): running Leiden community detection…")
                partition = self._run_leiden(graph, seed=seed)
            community_names = self._name_communities(graph, partition)
        else:
            logger.info("Step 1 (clustering): running Louvain community detection…")
            partition, community_names = self._run_louvain(graph)
        n_communities = len(set(partition.values()))
        logger.info("  %d communities found.", n_communities)

        # Step 1c — Leiden comparison partition (community_algorithm == "both").
        # Louvain stays the main partition for comparability with the reference
        # study; Leiden (Traag et al. 2019) guarantees connected communities,
        # which Louvain does not. We record both and the ARI between them.
        leiden_info: dict[str, Any] = {}
        if algo == "both":
            # The comparison partition is whichever algorithm is NOT the main one.
            if main_is_leiden:
                logger.info("Step 1c (clustering): Louvain comparison partition…")
                c_partition, _ = self._run_louvain(graph)
                main_name, cmp_name = "leiden", "louvain"
            else:
                logger.info("Step 1c (clustering): Leiden comparison partition…")
                c_partition = self._run_leiden(graph, seed=seed)
                main_name, cmp_name = "louvain", "leiden"
            leiden_info = self._leiden_comparison(
                graph, partition, c_partition, seed,
                main_name=main_name, comparison_name=cmp_name,
            )
            logger.info(
                "  %s (comparison): %d communities, modularity=%.4f; %s (main): %d, "
                "modularity=%.4f; ARI(main, comparison)=%.3f",
                cmp_name.capitalize(), leiden_info["n_communities"], leiden_info["modularity"],
                main_name.capitalize(), leiden_info["main_n_communities"],
                leiden_info["main_modularity"], leiden_info["ari_vs_main"],
            )

        # Log community sizes
        size_counts: Counter = Counter(partition.values())
        for comm_id, name in community_names.items():
            logger.info(
                "  Community %d (%r): %d concepts.",
                comm_id,
                name,
                size_counts[comm_id],
            )

        # Step 2 — second-order (paradigmatic) similarity matrix.
        # Computed ONCE here and reused by summaries, save_outputs (for
        # concept_neighbours.csv), and pyvis tooltips. Cheap on the
        # ≤200-concept graphs we work with (≤ 0.5s).
        logger.info(
            "Step 2 (clustering): computing PPMI cosine matrix for "
            "second-order similarity…"
        )
        cosine_matrix, cosine_concepts = compute_concept_similarity(graph)

        # Step 3 — connectivity scoring
        logger.info("Step 3 (clustering): computing per-year connectivity scores…")
        connectivity_df = self._compute_connectivity(corpus, partition, community_names)
        logger.info(
            "  Connectivity table: %d years × %d communities.",
            len(connectivity_df),
            len(connectivity_df.columns),
        )
        # Step 3b — the same measure over the citation side's period windows
        # (recomputed per window, NOT averaged from the yearly table, so a
        # window's value is the paper-weighted share exactly as per year).
        connectivity_windows_df = self._compute_connectivity_windows(
            corpus, partition, community_names
        )
        if connectivity_windows_df is not None:
            logger.info(
                "  Period-window connectivity: %d windows × %d communities.",
                len(connectivity_windows_df), len(community_names),
            )

        # Step 4 — community summaries (reuses the cached cosine matrix)
        logger.info("Step 4 (clustering): generating community summaries…")
        summaries = self._summarize_communities(
            graph, partition, community_names, corpus,
            cosine_matrix=cosine_matrix,
            cosine_concepts=cosine_concepts,
        )

        # Step 5 — Louvain stability bootstrap. Re-runs Louvain with N
        # different random seeds and reports the spread in n_communities,
        # modularity, and partition similarity (Adjusted Rand Index).
        # Cheap because Louvain on ≤200 nodes is <1s per run.
        if main_is_leiden and leiden_candidates is not None:
            logger.info("Step 5 (clustering): stability over the %d seeded Leiden runs of step 1…",
                        len(leiden_candidates["seeds"]))
            stability = self._stability_from_candidates(graph, partition, leiden_candidates)
        elif main_is_leiden:
            logger.info("Step 5 (clustering): bootstrap stability check (Leiden × seeds)…")
            stability = self._bootstrap_leiden_stability(
                graph, partition, cosine=cosine_matrix, cosine_concepts=cosine_concepts,
                n_runs=20,
            )
        else:
            logger.info("Step 5 (clustering): bootstrap stability check (Louvain × seeds)…")
            stability = bootstrap_louvain_stability(
                graph, partition,
                cosine=cosine_matrix, cosine_concepts=cosine_concepts,
                n_runs=20, resolution=self.config.louvain_resolution,
            )
        logger.info(
            "  n_communities: %.1f ± %.1f over %d runs; "
            "modularity: %.3f ± %.3f; mean ARI to main partition: %.3f",
            stability["n_communities_mean"], stability["n_communities_std"],
            stability["n_runs"],
            stability["modularity_mean"], stability["modularity_std"],
            stability["mean_ari_to_main"],
        )

        return CooccurrenceResult(
            graph=graph,
            partition=partition,
            community_names=community_names,
            connectivity_df=connectivity_df,
            community_summaries=summaries,
            run_id=run_id,
            output_dir=output_dir,
            cosine_matrix=cosine_matrix,
            cosine_concepts=cosine_concepts,
            stability=stability,
            leiden=leiden_info,
            connectivity_windows_df=connectivity_windows_df,
        )

    # ------------------------------------------------------------------
    # Step 1 — Leiden (leidenalg) and shared helpers
    # ------------------------------------------------------------------

    def _run_leiden(self, graph: nx.Graph, seed: int | None = None) -> dict[str, int]:
        """Leiden partition of the PPMI graph (Traag, Waltman & van Eck 2019).

        Uses the authors' reference implementation (leidenalg) on an igraph
        copy of the NetworkX graph. RBConfigurationVertexPartition with
        ``resolution_parameter = louvain_resolution`` optimises the same
        modularity objective as our Louvain call, so the two partitions are
        comparable; at resolution 1.0 it is standard Newman–Girvan modularity.

        networkx>=3.5 exposes ``nx.community.leiden_communities`` but has no
        native implementation (it only dispatches to a backend), which is why
        leidenalg + igraph are required. Returns concept → community_id.
        """
        try:
            import igraph as ig
            import leidenalg as la
        except ImportError as exc:
            raise ImportError(
                "community_algorithm='leiden'/'both' needs leidenalg and igraph "
                "(pyproject [viz] extra). Install: uv sync --extra viz   or   "
                "pip install leidenalg igraph"
            ) from exc

        nodes = sorted(graph.nodes())          # deterministic vertex order
        idx = {n: i for i, n in enumerate(nodes)}
        edges = [(idx[u], idx[v]) for u, v in graph.edges()]
        weights = [float(graph[u][v].get("pmi_score", 1.0)) for u, v in graph.edges()]
        g = ig.Graph(n=len(nodes), edges=edges)
        g.es["weight"] = weights
        part = la.find_partition(
            g,
            la.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=self.config.louvain_resolution,
            seed=seed if seed is not None else self.settings.reproducibility.random_seed,
        )
        return {nodes[i]: int(c) for i, c in enumerate(part.membership)}

    @staticmethod
    def _modularity(graph: nx.Graph, partition: dict[str, int], resolution: float) -> float:
        """Newman modularity of an arbitrary partition, weight = pmi_score.

        Computed with NetworkX for BOTH Louvain and Leiden so the two numbers
        are on exactly the same definition (python-louvain and igraph each
        have their own modularity routine).
        """
        groups: dict[int, set[str]] = defaultdict(set)
        for node, cid in partition.items():
            groups[cid].add(node)
        return float(nx.community.modularity(
            graph, list(groups.values()), weight="pmi_score", resolution=resolution,
        ))

    @staticmethod
    def _name_communities(graph: nx.Graph, partition: dict[str, int]) -> dict[int, str]:
        """Label each community by its highest weighted-degree member node."""
        names: dict[int, str] = {}
        for cid in sorted(set(partition.values())):
            members = [n for n, c in partition.items() if c == cid]
            wdeg = dict(graph.subgraph(members).degree(weight="pmi_score"))
            names[cid] = max(wdeg, key=wdeg.__getitem__) if wdeg else f"community_{cid}"
        return names

    def _leiden_comparison(
        self,
        graph: nx.Graph,
        main_partition: dict[str, int],
        leiden_partition: dict[str, int],
        seed: int,
        main_name: str = "louvain",
        comparison_name: str = "leiden",
    ) -> dict[str, Any]:
        """Assemble the leiden_comparison.json payload.

        Despite the file name (kept for older tooling), the payload describes a
        COMPARISON partition against the MAIN one; which algorithm plays which
        role is recorded in ``main_algorithm`` / ``comparison_algorithm``.
        ``leiden_partition`` is the comparison partition.
        """
        from sklearn.metrics import adjusted_rand_score

        nodes = sorted(graph.nodes())
        ari = float(adjusted_rand_score(
            [main_partition[n] for n in nodes], [leiden_partition[n] for n in nodes]
        ))
        res = self.config.louvain_resolution
        l_names = self._name_communities(graph, leiden_partition)
        l_sizes: Counter = Counter(leiden_partition.values())
        communities = []
        for cid in sorted(l_sizes, key=lambda c: -l_sizes[c]):
            members = [n for n, c in leiden_partition.items() if c == cid]
            wdeg = dict(graph.subgraph(members).degree(weight="pmi_score"))
            top = sorted(wdeg, key=wdeg.__getitem__, reverse=True)[: self.config.top_n_per_community]
            communities.append({
                "id": int(cid), "label": l_names[cid], "size": int(l_sizes[cid]),
                "top_concepts": top,
            })
        # how many Louvain communities are internally disconnected — the
        # defect Leiden was designed to remove (Traag et al. 2019)
        disconnected_main = 0
        for cid in set(main_partition.values()):
            members = [n for n, c in main_partition.items() if c == cid]
            if len(members) > 1 and not nx.is_connected(graph.subgraph(members)):
                disconnected_main += 1
        impl = {"leiden": "leidenalg.RBConfigurationVertexPartition", "louvain": "python-louvain"}
        return {
            "algorithm": f"{comparison_name} ({impl[comparison_name]})",
            "comparison_algorithm": comparison_name,
            "resolution": res,
            "seed": seed,
            "n_communities": len(l_sizes),
            "modularity": self._modularity(graph, leiden_partition, res),
            "main_algorithm": main_name,
            "main_implementation": impl[main_name],
            "main_n_communities": len(set(main_partition.values())),
            "main_modularity": self._modularity(graph, main_partition, res),
            "main_disconnected_communities": disconnected_main,
            "ari_vs_main": ari,
            "communities": communities,
            "partition": leiden_partition,
        }

    def _medoid_leiden_partition(
        self, graph: nx.Graph, base_seed: int
    ) -> tuple[dict[str, int], dict[str, Any]]:
        """Run Leiden at the base seed plus n_partition_seeds further seeds and
        return the medoid partition — the run with the highest mean Adjusted
        Rand Index to all the other runs — together with every candidate.

        A single seeded run is one draw from the set of near-optimal
        partitions that modularity admits; the medoid is the draw the others
        agree with most, so it is the most representative one to report. Ties
        are broken by seed order, so the choice is deterministic.
        """
        from sklearn.metrics import adjusted_rand_score

        n = self.config.n_partition_seeds
        seeds = [base_seed] + [s for s in range(1, n + 50) if s != base_seed][:n]
        nodes = sorted(graph.nodes())
        partitions = [self._run_leiden(graph, seed=s) for s in seeds]
        labels = [[p[node] for node in nodes] for p in partitions]
        k = len(seeds)
        ari = np.eye(k)
        for i in range(k):
            for j in range(i + 1, k):
                ari[i, j] = ari[j, i] = float(adjusted_rand_score(labels[i], labels[j]))
        mean_ari = (ari.sum(axis=1) - 1.0) / (k - 1)
        best = int(np.argmax(mean_ari))          # first max wins → deterministic
        logger.info(
            "  medoid: seed %d (mean ARI to the other %d runs %.3f); "
            "communities per run: %s",
            seeds[best], k - 1, mean_ari[best],
            sorted(Counter(len(set(p.values())) for p in partitions).items()),
        )
        return partitions[best], {
            "seeds": seeds, "partitions": partitions, "labels": labels,
            "mean_ari": mean_ari.tolist(), "selected_index": best,
            "selected_seed": seeds[best], "pairwise_ari": ari,
        }

    def _stability_from_candidates(
        self, graph: nx.Graph, main_partition: dict[str, int], cands: dict[str, Any]
    ) -> dict[str, Any]:
        """Stability statistics over the seeded runs already made in step 1
        (same payload as _bootstrap_leiden_stability, plus the selection)."""
        from sklearn.metrics import adjusted_rand_score

        res = self.config.louvain_resolution
        nodes = sorted(graph.nodes())
        main_labels = [main_partition[n] for n in nodes]
        others = [i for i in range(len(cands["seeds"])) if i != cands["selected_index"]]
        n_comms = [len(set(cands["partitions"][i].values())) for i in others]
        mods = [self._modularity(graph, cands["partitions"][i], res) for i in others]
        aris = [float(adjusted_rand_score(main_labels, cands["labels"][i])) for i in others]
        k = len(cands["seeds"])
        pairwise = cands["pairwise_ari"][np.triu_indices(k, 1)]
        return {
            "algorithm": "leiden",
            "selection": "medoid",
            "selected_seed": int(cands["selected_seed"]),
            "candidate_seeds": [int(s) for s in cands["seeds"]],
            "n_runs": len(others), "resolution": res,
            "n_communities_mean": round(float(np.mean(n_comms)), 2),
            "n_communities_std": round(float(np.std(n_comms)), 2),
            "n_communities_min": int(min(n_comms)), "n_communities_max": int(max(n_comms)),
            "n_communities_main": len(set(main_partition.values())),
            "modularity_mean": round(float(np.mean(mods)), 4),
            "modularity_std": round(float(np.std(mods)), 4),
            "mean_ari_to_main": round(float(np.mean(aris)), 4),
            "ari_to_main_std": round(float(np.std(aris)), 4),
            "mean_pairwise_ari": round(float(np.mean(pairwise)), 4),
            "min_pairwise_ari": round(float(np.min(pairwise)), 4),
        }

    def _bootstrap_leiden_stability(
        self, graph: nx.Graph, main_partition: dict[str, int],
        cosine: np.ndarray | None, cosine_concepts: list[str] | None, n_runs: int = 20,
    ) -> dict[str, Any]:
        """Leiden analogue of bootstrap_louvain_stability (used when Leiden is main)."""
        from sklearn.metrics import adjusted_rand_score
        nodes = sorted(graph.nodes())
        main_labels = [main_partition.get(n, -1) for n in nodes]
        res = self.config.louvain_resolution
        n_comms, mods, aris = [], [], []
        for s in range(1, n_runs + 1):
            part = self._run_leiden(graph, seed=s)
            n_comms.append(len(set(part.values())))
            mods.append(self._modularity(graph, part, res))
            aris.append(float(adjusted_rand_score(main_labels, [part.get(n, -1) for n in nodes])))
        return {
            "algorithm": "leiden",
            "n_runs": n_runs, "resolution": res,
            "n_communities_mean": round(float(np.mean(n_comms)), 2),
            "n_communities_std": round(float(np.std(n_comms)), 2),
            "n_communities_min": int(min(n_comms)), "n_communities_max": int(max(n_comms)),
            "modularity_mean": round(float(np.mean(mods)), 4),
            "modularity_std": round(float(np.std(mods)), 4),
            "mean_ari_to_main": round(float(np.mean(aris)), 4),
            "ari_to_main_std": round(float(np.std(aris)), 4),
        }

    # ------------------------------------------------------------------
    # Step 1 — Louvain
    # ------------------------------------------------------------------

    def _run_louvain(
        self, graph: nx.Graph
    ) -> tuple[dict[str, int], dict[int, str]]:
        """Run Louvain community detection on the PMI-weighted graph.

        Uses python-louvain (community.best_partition) with pmi_score as edge weight.
        Community names are derived from the highest weighted-degree node in each
        community — the concept most central to its cluster.

        Returns:
            partition: concept → community_id mapping.
            community_names: community_id → display name.
        """
        try:
            import community as community_louvain
        except ImportError as exc:
            raise ImportError(
                "python-louvain is required for community detection. "
                "Install with: pip install python-louvain"
            ) from exc

        seed = self.settings.reproducibility.random_seed
        resolution = self.config.louvain_resolution

        # best_partition uses edge weight for the modularity computation.
        # random_state ensures reproducibility across runs.
        partition: dict[str, int] = community_louvain.best_partition(
            graph,
            weight="pmi_score",
            resolution=resolution,
            random_state=seed,
        )

        # Compute modularity score for logging
        modularity = community_louvain.modularity(
            partition, graph, weight="pmi_score"
        )
        logger.info(
            "  Louvain: resolution=%.2f, seed=%d, modularity=%.4f.",
            resolution,
            seed,
            modularity,
        )

        # Name each community by its highest weighted-degree node
        # (the concept with the greatest sum of PMI scores to its community neighbours)
        community_ids = sorted(set(partition.values()))
        community_names: dict[int, str] = {}
        for comm_id in community_ids:
            members = [node for node, cid in partition.items() if cid == comm_id]
            subgraph = graph.subgraph(members)
            weighted_degrees = dict(subgraph.degree(weight="pmi_score"))
            if weighted_degrees:
                top_node = max(weighted_degrees, key=weighted_degrees.__getitem__)
                community_names[comm_id] = top_node
            else:
                community_names[comm_id] = f"community_{comm_id}"

        return partition, community_names

    # ------------------------------------------------------------------
    # Step 2 — connectivity scoring
    # ------------------------------------------------------------------

    def _compute_connectivity(
        self,
        corpus: ProcessedCorpus,
        partition: dict[str, int],
        community_names: dict[int, str],
    ) -> pd.DataFrame:
        """Compute per-year community connectivity (Wilden et al. Appendix A5).

        Connectivity definition (matching Wilden):
          For community k and year y:
          connectivity(k, y) = (# papers in y containing ≥1 concept from k)
                               / (total papers in y) × 100

        This measures how "present" a thematic community is in a given year's
        literature — a proxy for the theme's research activity in that year.

        The result is a DataFrame with:
          rows    = calendar years (sorted ascending)
          columns = community display names
          values  = connectivity % (0–100, raw, not normalised)

        For exact Appendix A5 replication, the most-connected community per year
        can be identified as the column with max value in each row.

        Args:
            corpus: ProcessedCorpus with papers and tokenized_docs.
            partition: concept → community_id mapping.
            community_names: community_id → display name.

        Returns:
            DataFrame of shape (n_years, n_communities).
        """
        # Build community concept sets for fast lookup
        community_concepts: dict[int, set[str]] = defaultdict(set)
        for concept, comm_id in partition.items():
            community_concepts[comm_id].add(concept)

        # Collect all years with at least one paper
        year_to_papers: dict[int, list] = defaultdict(list)
        for paper in corpus.papers:
            if paper.year is not None:
                year_to_papers[paper.year].append(paper)
        years = sorted(year_to_papers.keys())

        community_ids = sorted(community_names.keys())
        col_names = [community_names[cid] for cid in community_ids]

        rows = []
        for year in years:
            papers_in_year = year_to_papers[year]
            n_papers = len(papers_in_year)
            row = []
            for comm_id in community_ids:
                concepts = community_concepts[comm_id]
                # Count papers that contain at least one concept from this community
                hit_count = sum(
                    1
                    for paper in papers_in_year
                    if any(
                        tok in concepts
                        for tok in corpus.tokenized_docs.get(paper.uid, [])
                    )
                )
                connectivity_pct = (
                    (hit_count / n_papers * 100) if n_papers > 0 else 0.0
                )
                row.append(round(connectivity_pct, 1))
            rows.append(row)

        return pd.DataFrame(rows, index=years, columns=col_names)

    def _compute_connectivity_windows(
        self,
        corpus: ProcessedCorpus,
        partition: dict[str, int],
        community_names: dict[int, str],
    ) -> pd.DataFrame | None:
        """Connectivity per configured period window (see period_windows).

        Same definition as _compute_connectivity — share of papers in the
        window containing at least one concept of the community — computed
        directly on the window's papers. Returns None when no windows are
        configured. Windows are inclusive [start, end]; a paper belongs to
        the first window that contains its year.
        """
        windows = self.config.period_windows
        if not windows:
            return None
        community_concepts: dict[int, set[str]] = defaultdict(set)
        for concept, comm_id in partition.items():
            community_concepts[comm_id].add(concept)
        community_ids = sorted(community_names.keys())

        rows = []
        for start, end in windows:
            papers = [p for p in corpus.papers
                      if p.year is not None and start <= p.year <= end]
            row: dict[str, Any] = {"window": f"{start}–{end}", "n_papers": len(papers)}
            for comm_id in community_ids:
                concepts = community_concepts[comm_id]
                hits = sum(
                    1 for p in papers
                    if any(tok in concepts for tok in corpus.tokenized_docs.get(p.uid, []))
                )
                row[community_names[comm_id]] = (
                    round(hits / len(papers) * 100, 1) if papers else 0.0
                )
            rows.append(row)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Step 3 — community summaries
    # ------------------------------------------------------------------

    def _summarize_communities(
        self,
        graph: nx.Graph,
        partition: dict[str, int],
        community_names: dict[int, str],
        corpus: ProcessedCorpus,
        cosine_matrix: np.ndarray | None = None,
        cosine_concepts: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Generate a summary dict for each community.

        Each summary contains:
          - id: community integer id
          - name: display name (top-PMI-degree node)
          - size: number of concepts in the community
          - top_concepts: top-N concepts by weighted degree within community
          - mean_pmi: mean PMI score of intra-community edges
          - doc_coverage_pct: % of corpus papers containing ≥1 community concept

        Returns:
            List of summary dicts, one per community.
        """
        top_n = self.config.top_n_per_community
        total_papers = len(corpus.papers)
        community_ids = sorted(community_names.keys())

        # Build uid → token set for fast membership check
        uid_tokens: dict[str, set[str]] = {
            uid: set(toks) for uid, toks in corpus.tokenized_docs.items()
        }

        # Second-order (paradigmatic) similarity. Reuses the matrix passed in
        # from cluster() to avoid recomputation; falls back to computing it
        # here so callers outside cluster() (rerender scripts, tests) still work.
        if cosine_matrix is None or not cosine_concepts:
            cosine_matrix, cosine_concepts = compute_concept_similarity(graph)
        cohesion = community_cohesion_separation(
            cosine_matrix, cosine_concepts, partition
        )

        # Per-concept top-3 paradigmatic neighbours — for inclusion in the summary
        # so each top-concept row carries its semantic neighbours, not just its name.
        neighbours_df = top_k_neighbours_table(
            cosine_matrix, cosine_concepts, partition, k=3, min_sim=0.0
        )
        neighbours_by_concept: dict[str, list[dict[str, Any]]] = {}
        if not neighbours_df.empty:
            for c, sub in neighbours_df.groupby("concept"):
                neighbours_by_concept[c] = [
                    {
                        "neighbour": r["neighbour"],
                        "cosine": float(r["cosine_similarity"]),
                        "same_community": bool(r["same_community"]),
                    }
                    for _, r in sub.iterrows()
                ]

        summaries = []
        for comm_id in community_ids:
            members = [node for node, cid in partition.items() if cid == comm_id]
            subgraph = graph.subgraph(members)

            # Top concepts by weighted degree within community
            weighted_degrees = dict(subgraph.degree(weight="pmi_score"))
            top_concepts = sorted(
                members,
                key=lambda n: weighted_degrees.get(n, 0.0),
                reverse=True,
            )[:top_n]

            # Mean intra-community PMI
            intra_pmi = [
                d["pmi_score"]
                for _, _, d in subgraph.edges(data=True)
                if "pmi_score" in d
            ]
            mean_pmi = float(np.mean(intra_pmi)) if intra_pmi else 0.0

            # Document coverage
            concepts_set = set(members)
            hit_count = sum(
                1
                for toks in uid_tokens.values()
                if toks & concepts_set  # non-empty intersection
            )
            doc_coverage_pct = (
                round(hit_count / total_papers * 100, 1) if total_papers else 0.0
            )

            # Second-order metrics for this community
            comm_metrics = cohesion.get(comm_id, {})

            # Paradigmatic neighbours of the top concepts (k=3 each)
            top_concept_neighbours = {
                c: neighbours_by_concept.get(c, []) for c in top_concepts
            }

            summaries.append(
                {
                    "id": comm_id,
                    "name": community_names[comm_id],
                    "size": len(members),
                    "top_concepts": top_concepts,
                    "mean_pmi": round(mean_pmi, 4),
                    "doc_coverage_pct": doc_coverage_pct,
                    # Second-order (paradigmatic) coherence metrics:
                    "intra_cosine_mean": comm_metrics.get("intra_cosine_mean"),
                    "nearest_community_id": comm_metrics.get("nearest_community_id"),
                    "nearest_community_name": (
                        community_names.get(comm_metrics["nearest_community_id"])
                        if comm_metrics.get("nearest_community_id") is not None
                        else None
                    ),
                    "nearest_community_sim": comm_metrics.get("nearest_community_sim"),
                    "cohesion_quality": comm_metrics.get("cohesion_quality"),
                    "top_concept_neighbours": top_concept_neighbours,
                }
            )

        return summaries


# ---------------------------------------------------------------------------
# Output artifact writers
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Second-order (paradigmatic) similarity
# ---------------------------------------------------------------------------
#
# The PMI-weighted edges in the graph give us *first-order* (syntagmatic)
# co-occurrence: two concepts are linked if they appear together in a window.
# But Jurafsky & Martin (2025, Ch. 5) and Schütze & Pedersen (1993) point out
# that another important relation is *second-order* (paradigmatic) similarity:
# two concepts are similar if they share neighbours, even when they rarely
# co-occur themselves. The classical example: "wrote" and "said" rarely
# co-occur in a sentence but appear in very similar contexts.
#
# To recover it we treat each row of the PMI matrix (a concept's vector of
# PMI scores with every other concept) as a sparse embedding and compute
# cosine similarity between rows. Because we already drop edges with PMI < 0
# (see _compute_pmi), the row values are non-negative — this is the PPMI
# (Positive PMI) representation, which Jurafsky & Martin recommend as the
# standard weighting for sparse semantic vectors.


def compute_concept_similarity(
    graph: nx.Graph,
) -> tuple[np.ndarray, list[str]]:
    """Cosine similarity on PPMI row vectors — second-order concept similarity.

    Args:
        graph: PMI-weighted concept graph (output of ConceptExtractor.extract).

    Returns:
        (cosine_matrix, concept_list) where cosine_matrix is symmetric (n,n)
        with diagonal 1.0 and concept_list is the row/column ordering.
    """
    concepts = sorted(graph.nodes())
    idx = {c: i for i, c in enumerate(concepts)}
    n = len(concepts)
    ppmi = np.zeros((n, n), dtype=np.float32)
    for u, v, data in graph.edges(data=True):
        i, j = idx[u], idx[v]
        score = float(data.get("pmi_score", 0.0))
        if score > 0:           # PPMI: clip negatives at 0 (already done by min_pmi)
            ppmi[i, j] = score
            ppmi[j, i] = score
    # L2-normalise rows so the dot product equals cosine.
    norms = np.linalg.norm(ppmi, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    ppmi_unit = ppmi / norms
    cosine = ppmi_unit @ ppmi_unit.T
    np.fill_diagonal(cosine, 1.0)
    return cosine, concepts


def top_k_neighbours_table(
    cosine: np.ndarray,
    concepts: list[str],
    partition: dict[str, int] | None = None,
    k: int = 10,
    min_sim: float = 0.0,
) -> pd.DataFrame:
    """For each concept, its top-k cosine-similar concepts (excluding itself).

    Args:
        cosine: Symmetric similarity matrix from compute_concept_similarity.
        concepts: Concept ordering matching cosine rows.
        partition: Optional concept→community_id map. If given, the output
                   includes the community of each concept and each neighbour.
        k: Number of neighbours per concept.
        min_sim: Drop neighbours below this cosine similarity (default 0).

    Returns:
        DataFrame with columns:
            concept, neighbour, rank, cosine_similarity,
            (concept_community, neighbour_community, same_community  — if partition)
    """
    rows: list[dict] = []
    for i, c in enumerate(concepts):
        sim = cosine[i].copy()
        sim[i] = -np.inf
        order = platform_stable(sim).argsort()[::-1][:k]
        for rank, j in enumerate(order, start=1):
            s = float(sim[j])
            if s <= min_sim:
                break
            row = {
                "concept": c,
                "rank": rank,
                "neighbour": concepts[j],
                "cosine_similarity": round(s, 4),
            }
            if partition is not None:
                row["concept_community"] = partition.get(c)
                row["neighbour_community"] = partition.get(concepts[j])
                row["same_community"] = (
                    row["concept_community"] == row["neighbour_community"]
                )
            rows.append(row)
    return pd.DataFrame(rows)


def community_cohesion_separation(
    cosine: np.ndarray,
    concepts: list[str],
    partition: dict[str, int],
) -> dict[int, dict[str, Any]]:
    """Per-community semantic-coherence metrics on the PPMI cosine matrix.

    For each community we report:
        intra_cosine_mean    — average pairwise cosine within the community
                               (higher = community members are paradigmatically
                                close, i.e. share similar neighbour profiles)
        nearest_community_id — id of the most-similar other community
                               (mean cosine across all cross-community pairs)
        nearest_community_sim — that mean cosine
        cohesion_quality     — intra - nearest_external, in [-1, 1]; higher
                               means the community is internally tight and
                               externally distinct (silhouette-like).

    Singleton communities and absent concepts return NaN for intra_cosine.
    """
    idx = {c: i for i, c in enumerate(concepts)}
    members_by_cid: dict[int, list[int]] = {}
    for c, cid in partition.items():
        if c in idx:
            members_by_cid.setdefault(cid, []).append(idx[c])

    out: dict[int, dict[str, Any]] = {}
    for cid, idxs in members_by_cid.items():
        # Intra-community mean cosine (upper triangle, excluding diagonal)
        if len(idxs) < 2:
            intra = float("nan")
        else:
            sub = cosine[np.ix_(idxs, idxs)]
            upper = sub[np.triu_indices(len(idxs), k=1)]
            intra = float(upper.mean()) if upper.size else float("nan")

        # Nearest other community by mean cross-community cosine
        nearest_cid = None
        nearest_sim = float("-inf")
        for other_cid, other_idxs in members_by_cid.items():
            if other_cid == cid or not other_idxs:
                continue
            cross = cosine[np.ix_(idxs, other_idxs)]
            mean = float(cross.mean()) if cross.size else 0.0
            if mean > nearest_sim:
                nearest_sim = mean
                nearest_cid = other_cid
        if nearest_cid is None:
            nearest_sim_out = float("nan")
            quality = float("nan")
        else:
            nearest_sim_out = nearest_sim
            quality = (
                intra - nearest_sim if not np.isnan(intra) else float("nan")
            )

        out[cid] = {
            "intra_cosine_mean": round(intra, 4) if not np.isnan(intra) else None,
            "nearest_community_id": nearest_cid,
            "nearest_community_sim": (
                round(nearest_sim_out, 4) if not np.isnan(nearest_sim_out) else None
            ),
            "cohesion_quality": (
                round(quality, 4) if not np.isnan(quality) else None
            ),
        }
    return out


# ---------------------------------------------------------------------------
# Louvain stability bootstrap
# ---------------------------------------------------------------------------
#
# Louvain is stochastic (it visits nodes in a randomised order, so different
# random seeds can converge to slightly different partitions). For the
# supervisor to trust a particular community structure, we should know how
# stable that structure is across reruns.
#
# Strategy (Antoniak & Mimno 2018 in spirit, adapted to our deterministic
# graph): rerun Louvain `n_runs` times with different random_state values,
# then report:
#   - mean ± std of n_communities discovered
#   - mean ± std of modularity Q
#   - mean ± std of mean_intra_cosine (using the fixed cosine matrix)
#   - mean Adjusted Rand Index between each bootstrap partition and the
#     main (config-seed) partition — measures how similar the partitions are
#     to the one we actually use; 1.0 = identical, 0.0 = random agreement.


def bootstrap_louvain_stability(
    graph: nx.Graph,
    main_partition: dict[str, int],
    cosine: np.ndarray | None = None,
    cosine_concepts: list[str] | None = None,
    n_runs: int = 20,
    resolution: float = 1.0,
) -> dict[str, Any]:
    """Run Louvain ``n_runs`` times with different seeds and summarise spread.

    Args:
        graph: PPMI-weighted concept graph.
        main_partition: The canonical partition we will actually use (from
            cluster()); we compare each bootstrap run to this via ARI.
        cosine: Optional cached PPMI cosine matrix. If provided, we compute
            mean intra-community cosine per run; otherwise we skip that metric.
        cosine_concepts: Concept ordering matching ``cosine`` rows.
        n_runs: Number of bootstrap reruns (Louvain is fast on ≤200 nodes).
        resolution: Louvain resolution to use across all reruns.

    Returns:
        Dict with summary statistics. Keys: ``n_runs``,
        ``n_communities_mean/std/min/max``, ``modularity_mean/std``,
        ``mean_intra_cosine_mean/std`` (if cosine given),
        ``mean_ari_to_main``.
    """
    try:
        import community as community_louvain  # python-louvain
    except ImportError as exc:
        raise ImportError(
            "python-louvain is required for stability bootstrap"
        ) from exc

    try:
        from sklearn.metrics import adjusted_rand_score
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for Adjusted Rand Index"
        ) from exc

    # Build the reference label vector once. Sorting node ids guarantees
    # both partitions are aligned to the same order before ARI.
    nodes = sorted(graph.nodes())
    main_labels = np.array([main_partition.get(n, -1) for n in nodes])

    rng_seeds = list(range(1, n_runs + 1))  # avoid 0 (often used as 'no seed' sentinel)
    n_comms: list[int] = []
    modularities: list[float] = []
    intra_cosines: list[float] = []
    aris: list[float] = []

    cos_idx = {c: i for i, c in enumerate(cosine_concepts or [])}

    for seed in rng_seeds:
        partition = community_louvain.best_partition(
            graph, weight="pmi_score", random_state=seed, resolution=resolution
        )
        labels = np.array([partition.get(n, -1) for n in nodes])
        # Modularity (Newman–Girvan Q) for this partition
        try:
            q = community_louvain.modularity(partition, graph, weight="pmi_score")
        except Exception:
            q = float("nan")
        n_comms.append(len(set(partition.values())))
        modularities.append(float(q))
        aris.append(float(adjusted_rand_score(main_labels, labels)))

        # Mean intra-community cosine, if cosine matrix is available
        if cosine is not None and cos_idx:
            by_cid: dict[int, list[int]] = {}
            for c, cid in partition.items():
                if c in cos_idx:
                    by_cid.setdefault(cid, []).append(cos_idx[c])
            per_comm_means = []
            for idxs in by_cid.values():
                if len(idxs) < 2:
                    continue
                sub = cosine[np.ix_(idxs, idxs)]
                upper = sub[np.triu_indices(len(idxs), k=1)]
                if upper.size:
                    per_comm_means.append(float(upper.mean()))
            if per_comm_means:
                intra_cosines.append(float(np.mean(per_comm_means)))

    summary: dict[str, Any] = {
        "n_runs": n_runs,
        "resolution": resolution,
        "n_communities_mean": round(float(np.mean(n_comms)), 2),
        "n_communities_std":  round(float(np.std(n_comms)), 2),
        "n_communities_min":  int(np.min(n_comms)),
        "n_communities_max":  int(np.max(n_comms)),
        "modularity_mean":    round(float(np.mean(modularities)), 4),
        "modularity_std":     round(float(np.std(modularities)), 4),
        "mean_ari_to_main":   round(float(np.mean(aris)), 4),
        "ari_to_main_std":    round(float(np.std(aris)), 4),
    }
    if intra_cosines:
        summary["mean_intra_cosine_mean"] = round(float(np.mean(intra_cosines)), 4)
        summary["mean_intra_cosine_std"]  = round(float(np.std(intra_cosines)), 4)
    return summary


def save_outputs(result: CooccurrenceResult) -> None:
    """Write all co-occurrence output artifacts to result.output_dir.

    Files written:
      concept_network.gexf         — NetworkX graph for Gephi import
      concept_network.json         — node-link JSON for programmatic use
      community_membership.csv     — concept → community_id, community_name of the
                                     reported partition (every concept, not top-10)
      community_summary.json       — community names, top concepts, stats,
                                     plus second-order cohesion metrics
      connectivity_table.csv       — REMOVED 2026-06-21 (Parquet is enough; temporal/ supersedes for display)
      connectivity_table.parquet   — same, for downstream use
      concept_neighbours.csv       — top-K paradigmatic (PPMI-cosine) neighbours
                                     per concept; surfaces second-order similarity
      concept_network.html         — interactive pyvis visualization
      connectivity_heatmap.png     — REMOVED 2026-06-21 (temporal/viz/heatmap_cooccurrence.html supersedes it)

    Args:
        result: CooccurrenceResult from ConceptClustering.cluster().
    """
    out_dir = result.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- reported partition, persisted in full -------------------------------
    # community_summary.json lists only the top-10 concepts per community, and
    # nothing downstream must re-derive the partition (a re-run of Louvain at a
    # fixed seed is NOT the reported Leiden medoid — that mismatch put a
    # different partition into papers.csv until 2026-09-10). The membership is
    # therefore written as its own table and stamped on every node, so the
    # GEXF / JSON network and the paper index all carry the same partition.
    membership_rows = [
        {"concept": concept, "community_id": int(cid),
         "community_name": result.community_names.get(cid, f"c{cid}")}
        for concept, cid in sorted(result.partition.items(), key=lambda kv: (kv[1], kv[0]))
    ]
    membership_path = out_dir / "community_membership.csv"
    pd.DataFrame(membership_rows).to_csv(membership_path, index=False)
    logger.info("Saved community membership: %s (%d concepts, %d communities)",
                membership_path, len(membership_rows), len(set(result.partition.values())))
    for concept, cid in result.partition.items():
        if concept in result.graph:
            result.graph.nodes[concept]["community_id"] = int(cid)
            result.graph.nodes[concept]["community"] = result.community_names.get(cid, f"c{cid}")

    # --- GEXF ---
    gexf_path = out_dir / "concept_network.gexf"
    nx.write_gexf(result.graph, str(gexf_path))
    logger.info("Saved GEXF: %s", gexf_path)

    # --- node-link JSON ---
    json_path = out_dir / "concept_network.json"
    data = nx.node_link_data(result.graph)
    json_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Saved JSON: %s", json_path)

    # --- community summary JSON ---
    summary_path = out_dir / "community_summary.json"
    summary_path.write_text(
        json.dumps(result.community_summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Saved community summary: %s", summary_path)

    # --- concept neighbours CSV (top-10 paradigmatic neighbours per concept) ---
    # Reuse the cached cosine matrix when present (built by cluster()); fall
    # back to recomputing for results constructed outside the main pipeline.
    if result.cosine_matrix is not None and len(result.cosine_concepts):
        cosine_matrix, cosine_concepts = result.cosine_matrix, result.cosine_concepts
    else:
        cosine_matrix, cosine_concepts = compute_concept_similarity(result.graph)
    neighbours_df = top_k_neighbours_table(
        cosine_matrix, cosine_concepts, partition=result.partition, k=10, min_sim=0.0
    )
    neighbours_path = out_dir / "concept_neighbours.csv"
    neighbours_df.to_csv(neighbours_path, index=False)
    logger.info(
        "Saved concept neighbours: %s (%d rows for %d concepts)",
        neighbours_path, len(neighbours_df), len(cosine_concepts),
    )

    # --- Louvain stability summary ---
    if result.stability:
        stability_path = out_dir / "stability_summary.json"
        stability_path.write_text(
            json.dumps(result.stability, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Saved stability summary: %s", stability_path)

    # --- period-window connectivity (config.period_windows; skipped if empty) ---
    if result.connectivity_windows_df is not None:
        win_path = out_dir / "connectivity_windows.csv"
        result.connectivity_windows_df.to_csv(win_path, index=False)
        logger.info("Saved period-window connectivity: %s", win_path)

    # --- Leiden comparison (community_algorithm == "both") ---
    if result.leiden:
        leiden_path = out_dir / "leiden_comparison.json"
        leiden_path.write_text(
            json.dumps(result.leiden, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info(
            "Saved comparison partition: %s (%s %d vs main %s %d communities, ARI=%.3f)",
            leiden_path, result.leiden.get("comparison_algorithm", "leiden"),
            result.leiden["n_communities"], result.leiden.get("main_algorithm", "louvain"),
            result.leiden["main_n_communities"], result.leiden["ari_vs_main"],
        )

    # --- connectivity table Parquet (KEPT — temporal track reads this) ---
    # The Wilden-style connectivity surface lives in temporal/ now (across
    # all four methods), but TemporalAnalyzer still loads cooc's own per-year
    # per-concept table from here. The duplicate .csv and the .png heatmap
    # were removed on 2026-06-21 (supervisor decision); the Parquet stays.
    parquet_path = out_dir / "connectivity_table.parquet"
    df_reset = result.connectivity_df.copy()
    df_reset.index.name = "year"
    df_reset.reset_index().to_parquet(parquet_path, index=False)
    logger.info("Saved connectivity table Parquet: %s", parquet_path)

    # --- pyvis HTML ---
    html_path = out_dir / "concept_network.html"
    _build_pyvis_html(result, html_path)
    logger.info("Saved pyvis HTML: %s", html_path)

    # --- supervisor-facing community tables -----------------------------
    # community_table.{md,csv,html} + community_year_activity.html.
    # Replaces the previous scripts/figures/cooccurrence_tables.py subprocess hook
    # — the logic now lives in src/litsynth/text_mining/community_tables.py and runs
    # inline like every other artefact above.
    from litsynth.text_mining.community_tables import write_community_tables
    table_meta = write_community_tables(out_dir)
    if table_meta:
        logger.info(
            "Saved community tables: %d substantive of %d communities "
            "(modularity=%.3f, ARI=%.3f)",
            table_meta["n_substantive"], table_meta["total_communities"],
            table_meta["modularity"], table_meta["ari"],
        )


def _build_pyvis_html(
    result: CooccurrenceResult,
    output_path: Path,
    min_community_size: int = 5,
    max_visible_nodes: int = 90,
    edge_pmi_quantile: float = 0.60,
) -> None:
    """Build an interactive pyvis HTML visualization of the concept network.

    Visual design:
      - Drops Louvain micro-communities (size < ``min_community_size``) — they
        are usually publisher boilerplate or POS-filter slip-throughs and create
        visual noise without thematic content.
      - Caps to top ``max_visible_nodes`` by document frequency so dense
        graphs stay readable; 90 keeps each node's label legible at default zoom.
      - Drops the bottom ``edge_pmi_quantile`` fraction of edges so only the
        most informative co-occurrence links are drawn (default 0.60 is
        aggressive but produces clean community boundaries).
      - Sqrt scaling on node size — large nodes don't dominate the view.
      - Bigger, anti-collision repulsion so communities visually separate.
      - White background and black labels (more readable on a screen and prints
        cleanly for slides).
      - Coloured legend appended below the graph so the supervisor can map
        community colour → name without hovering individual nodes.
    """
    try:
        from pyvis.network import Network
    except ImportError as exc:
        raise ImportError(
            "pyvis is required for HTML export. pip install pyvis"
        ) from exc

    graph = result.graph
    partition = result.partition
    community_names = result.community_names

    # Second-order data for tooltips: top-3 paradigmatic neighbours per node
    # and per-community cohesion stats. Pulled from the cached cosine matrix
    # if present; otherwise computed here (legacy path for results built
    # outside the main pipeline, e.g. by rerender_cooccurrence_viz.py).
    if result.cosine_matrix is not None and len(result.cosine_concepts):
        cosine, cos_concepts = result.cosine_matrix, result.cosine_concepts
    else:
        cosine, cos_concepts = compute_concept_similarity(graph)
    _nbrs_df = top_k_neighbours_table(
        cosine, cos_concepts, partition=partition, k=3, min_sim=0.0
    )
    node_neighbours: dict[str, list[dict[str, Any]]] = {}
    if not _nbrs_df.empty:
        for c, sub in _nbrs_df.groupby("concept"):
            node_neighbours[c] = sub.to_dict("records")

    # Pull per-community cohesion stats from the summary (avoid recomputing).
    comm_metrics: dict[int, dict[str, Any]] = {
        s["id"]: s for s in result.community_summaries
    }

    # ---- Drop tiny "noise" communities (1–4 nodes) ----------------------
    sizes = Counter(partition.values())
    keep_communities = {cid for cid, sz in sizes.items() if sz >= min_community_size}
    keep_nodes = {n for n, cid in partition.items() if cid in keep_communities}

    # ---- Cap to top-N nodes by document frequency -----------------------
    candidates = sorted(
        ((n, d) for n, d in graph.nodes(data=True) if n in keep_nodes),
        key=lambda x: x[1].get("document_frequency", 0),
        reverse=True,
    )[:max_visible_nodes]
    visible_nodes = {n for n, _ in candidates}

    if not visible_nodes:
        logger.warning("No visible nodes after filtering; skipping pyvis output.")
        return

    K_visible = len({partition[n] for n in visible_nodes})
    N_full = graph.number_of_nodes()

    # ---- Color palette (ColorBrewer-like, distinct hues for slides) -----
    PALETTE = [
        "#1f78b4", "#33a02c", "#e31a1c", "#ff7f00", "#6a3d9a",
        "#b15928", "#a6cee3", "#b2df8a", "#fb9a99", "#fdbf6f",
        "#cab2d6", "#ffff99",
    ]
    sorted_keep = sorted(keep_communities)
    comm_color = {cid: PALETTE[i % len(PALETTE)] for i, cid in enumerate(sorted_keep)}

    # ---- Node size scaling (sqrt of doc_freq → less dominance by big nodes) ----
    doc_freqs = [d.get("document_frequency", 1) for _, d in candidates]
    min_freq = max(min(doc_freqs), 1)
    max_freq = max(doc_freqs)
    sqrt_min, sqrt_max = math.sqrt(min_freq), math.sqrt(max_freq)
    sqrt_range = max(sqrt_max - sqrt_min, 1.0)

    # ---- Edge filter: keep only top (1 - edge_pmi_quantile) PMI edges ---
    visible_edges = [
        (u, v, d) for u, v, d in graph.edges(data=True)
        if u in visible_nodes and v in visible_nodes
    ]
    if visible_edges:
        all_pmi = sorted(d.get("pmi_score", 0.0) for _, _, d in visible_edges)
        cutoff = all_pmi[int(len(all_pmi) * edge_pmi_quantile)] if all_pmi else 0.0
        visible_edges = [(u, v, d) for u, v, d in visible_edges
                         if d.get("pmi_score", 0.0) >= cutoff]
    max_pmi = max((d.get("pmi_score", 0.0) for _, _, d in visible_edges), default=1.0)

    # Mean cohesion quality across the visible communities (a single
    # quality-at-a-glance figure for the heading).
    visible_qualities = [
        comm_metrics[cid].get("cohesion_quality")
        for cid in {partition[n] for n in visible_nodes}
        if comm_metrics.get(cid, {}).get("cohesion_quality") is not None
    ]
    mean_quality_str = (
        f", mean cohesion {np.mean(visible_qualities):+.2f}"
        if visible_qualities else ""
    )
    title = (
        f"Concept co-occurrence network — {len(visible_nodes)} of {N_full} concepts, "
        f"{K_visible} thematic communities{mean_quality_str}"
    )
    net = Network(
        height="800px",
        width="100%",
        bgcolor="#ffffff",
        font_color="#1a1a1a",
        heading=title,
        notebook=False,
    )

    # Wilden-style physics — very strong repulsion + long springs + low
    # central gravity so the Louvain communities visibly fly apart into
    # clear, well-separated clusters. Combined with the per-community
    # label anchor nodes added below, the result reads like Wilden et
    # al. (2018) Figure 2: distinct cluster regions, each annotated with
    # the community name in big type at its center.
    net.set_options("""
    {
      "physics": {
        "enabled": true,
        "barnesHut": {
          "gravitationalConstant": -22000,
          "centralGravity": 0.05,
          "springLength": 260,
          "springConstant": 0.02,
          "damping": 0.45,
          "avoidOverlap": 0.85
        },
        "solver": "barnesHut",
        "stabilization": {"iterations": 400, "fit": true, "updateInterval": 25},
        "minVelocity": 0.5
      },
      "interaction": {
        "hover": true,
        "navigationButtons": true,
        "tooltipDelay": 100,
        "hideEdgesOnDrag": true
      },
      "edges": {
        "smooth": {"type": "continuous"},
        "selectionWidth": 2,
        "color": {"opacity": 0.55}
      },
      "nodes": {
        "borderWidth": 1.5,
        "borderWidthSelected": 3,
        "shadow": {"enabled": true, "color": "rgba(0,0,0,0.15)", "size": 6, "x": 1, "y": 2},
        "font": {"size": 14, "color": "#1a1a1a", "strokeWidth": 2, "strokeColor": "#ffffff"}
      }
    }
    """)

    for node, data in candidates:
        comm_id = partition.get(node, 0)
        color = comm_color.get(comm_id, "#aaaaaa")
        doc_freq = data.get("document_frequency", 1)
        # sqrt scaling: [sqrt_min, sqrt_max] → [12, 42]
        size = 12 + 30 * (math.sqrt(doc_freq) - sqrt_min) / sqrt_range
        comm_label = community_names.get(comm_id, str(comm_id))

        # --- enriched tooltip: identity + community stats + paradigmatic neighbours ---
        cm = comm_metrics.get(comm_id, {})
        intra = cm.get("intra_cosine_mean")
        quality = cm.get("cohesion_quality")
        community_line = (
            f"community = <b>{comm_label}</b>"
            + (f" (cohesion {quality:+.2f}, intra {intra:.2f})"
               if intra is not None and quality is not None else "")
        )
        nbr_lines = ""
        nbrs = node_neighbours.get(node, [])
        if nbrs:
            items = []
            for n in nbrs:
                marker = "•" if n["same_community"] else "↗"
                items.append(
                    f"&nbsp;&nbsp;{marker} {n['neighbour']} "
                    f"<i>(cos {n['cosine_similarity']:.2f})</i>"
                )
            nbr_lines = "<br><i>paradigmatic neighbours:</i><br>" + "<br>".join(items)
        tooltip = (
            f"<b>{node}</b><br>"
            f"doc_freq = {doc_freq}<br>"
            f"{community_line}"
            f"{nbr_lines}"
        )

        net.add_node(
            node,
            label=node,
            color=color,
            size=float(size),
            title=tooltip,
            group=str(comm_id),
        )

    # --- Community-label anchor nodes -----------------------------------
    # For each visible community, add a small "anchor" node carrying the
    # community name in big type. Anchors are connected to the top-K
    # highest-degree members of their community by weak invisible edges,
    # so the physics layout naturally drags each anchor to its cluster's
    # visual center — same effect as the dashed ellipses + handwritten
    # labels in Wilden et al. (2018) Figure 2.
    ANCHORS_PER_COMM_LINKS = 4  # weak edges per anchor → cluster centroid pull
    visible_by_community: dict[int, list[str]] = {}
    for node in visible_nodes:
        visible_by_community.setdefault(partition.get(node, 0), []).append(node)

    for comm_id, members in visible_by_community.items():
        if len(members) < min_community_size:
            continue
        anchor_id = f"__label__{comm_id}"
        label_text = community_names.get(comm_id, str(comm_id)).upper()
        color = comm_color.get(comm_id, "#aaaaaa")
        # Light tint version of the community color for the anchor body
        # so it reads as "belongs to this community" without distracting
        # from the concept nodes.
        net.add_node(
            anchor_id,
            label=label_text,
            color={
                "background": color + "33",  # 33 = ~20% opacity hex
                "border": color,
                "highlight": {"background": color + "55", "border": color},
            },
            size=22,
            shape="box",
            font={
                "size": 26,
                "color": "#1a1a1a",
                "face": "Inter, system-ui, sans-serif",
                "bold": True,
                "strokeWidth": 4,
                "strokeColor": "#ffffff",
            },
            borderWidth=2,
            title=f"<b>Community: {community_names.get(comm_id, comm_id)}</b><br>"
                  f"{len(members)} visible concepts",
            mass=3.0,  # heavier so it sits near centroid, harder to push around
        )

        # Pick the top members by document_frequency to bind the anchor to —
        # connecting to ALL members would dominate the layout; connecting to
        # the top few keeps the anchor near the cluster's centre of mass.
        scored = sorted(
            members,
            key=lambda n: graph.nodes[n].get("document_frequency", 0),
            reverse=True,
        )[:ANCHORS_PER_COMM_LINKS]
        for member in scored:
            net.add_edge(
                anchor_id,
                member,
                width=0.1,
                color={"color": "#ffffff", "opacity": 0.0},  # invisible
                physics=True,
                length=120,  # short pull so anchor stays close
            )

    for u, v, data in visible_edges:
        pmi = data.get("pmi_score", 0.0)
        width = max(0.4, min(5.0, 0.4 + 4.6 * pmi / max_pmi))
        comm_u = partition.get(u, 0)
        edge_color = comm_color.get(comm_u, "#cccccc")
        net.add_edge(
            u, v,
            width=float(width),
            color={"color": edge_color, "opacity": 0.45},
            title=f"PMI = {pmi:.2f}",
        )

    net.write_html(str(output_path))

    # Post-process: inject an inline legend (community colour → label) below
    # the pyvis canvas. pyvis offers no native legend, but a quick HTML insert
    # turns the network from "what does each colour mean?" into a one-glance
    # readable diagram.
    visible_community_sizes = Counter(
        partition[n] for n in visible_nodes
    )
    legend_items = sorted(
        ((cid, comm_color[cid], community_names.get(cid, str(cid)),
          visible_community_sizes[cid])
         for cid in keep_communities if cid in visible_community_sizes),
        key=lambda x: -x[3],  # largest community first
    )
    legend_html = (
        "<div style=\"font-family:system-ui,sans-serif;"
        "padding:14px 22px;background:#fafafa;border-top:1px solid #e0e0e0;\">"
        "<div style=\"font-size:13px;color:#555;margin-bottom:8px;\">"
        "<b>Communities (colour-coded):</b> click a community label below or "
        "hover any node for details. Bottom-right buttons let you zoom/pan."
        "</div>"
        "<div style=\"display:flex;flex-wrap:wrap;gap:14px;\">"
    )
    for cid, color, name, size in legend_items:
        cm = comm_metrics.get(cid, {})
        quality = cm.get("cohesion_quality")
        intra = cm.get("intra_cosine_mean")
        cohesion_str = ""
        if quality is not None and intra is not None:
            cohesion_str = (
                f" <span style=\"color:#999;\">"
                f"[cohesion {quality:+.2f}, intra {intra:.2f}]</span>"
            )
        legend_html += (
            "<span style=\"display:inline-flex;align-items:center;"
            "font-size:13px;color:#1a1a1a;\">"
            f"<span style=\"display:inline-block;width:14px;height:14px;"
            f"background:{color};border:1px solid #888;margin-right:6px;"
            "border-radius:3px;\"></span>"
            f"<b>{name}</b><span style=\"color:#888;margin-left:5px;\">"
            f"({size} concepts)</span>{cohesion_str}</span>"
        )
    legend_html += "</div>"

    # Stability footer (optional, only if bootstrap data is on the result)
    if result.stability:
        st = result.stability
        legend_html += (
            "<div style=\"margin-top:10px;padding-top:8px;border-top:1px dashed #ccc;"
            "font-size:12px;color:#777;\">"
            "<b>Stability bootstrap:</b> "
            f"{st['n_runs']} Louvain reruns with different seeds → "
            f"{st['n_communities_mean']} ± {st['n_communities_std']} communities, "
            f"modularity {st['modularity_mean']:.3f} ± {st['modularity_std']:.3f}, "
            f"mean ARI to shown partition {st['mean_ari_to_main']:.3f} "
            "(1.0 = identical, 0.0 = random)."
            "</div>"
        )
    legend_html += "</div>"

    html = output_path.read_text(encoding="utf-8")
    # pyvis closes its container with </div></body> at the end. Inject the
    # legend just before </body> so it sits beneath the graph.
    if "</body>" in html:
        html = html.replace("</body>", legend_html + "</body>", 1)
        output_path.write_text(html, encoding="utf-8")


def _build_connectivity_heatmap(
    connectivity_df: pd.DataFrame, output_path: Path
) -> None:
    """Build a publication-ready heatmap of the connectivity table.

    Spec:
      - Years on y-axis (rows), communities on x-axis (columns)
      - Color: sequential Blues colormap, value = connectivity %
      - Annotate each cell with integer percentage
      - Figsize: (max(12, K*1.2), max(8, Y*0.4)) where K=cols, Y=rows
      - 200 DPI, tight_layout, spine removal, no gridlines

    Args:
        connectivity_df: DataFrame from ConceptClustering (rows=years, cols=communities).
        output_path: Where to write the PNG.
    """
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend for server/notebook use
    import matplotlib.pyplot as plt

    K = len(connectivity_df.columns)
    Y = len(connectivity_df)
    figsize = (max(12, K * 1.2), max(8, Y * 0.4))

    fig, ax = plt.subplots(figsize=figsize)

    # Draw heatmap manually for full control
    data = connectivity_df.values.astype(float)
    im = ax.imshow(data, cmap="Blues", aspect="auto", vmin=0, vmax=100)

    # Axis ticks
    ax.set_xticks(range(K))
    ax.set_xticklabels(
        connectivity_df.columns, rotation=45, ha="right", fontsize=9
    )
    ax.set_yticks(range(Y))
    ax.set_yticklabels([str(y) for y in connectivity_df.index], fontsize=9)

    # Cell annotations
    for y_idx in range(Y):
        for x_idx in range(K):
            val = data[y_idx, x_idx]
            text_color = "white" if val > 60 else "black"
            ax.text(
                x_idx,
                y_idx,
                f"{int(round(val))}",
                ha="center",
                va="center",
                fontsize=7,
                color=text_color,
            )

    # Labels and title
    ax.set_xlabel("Thematic Community", fontsize=11)
    ax.set_ylabel("Year", fontsize=11)
    ax.set_title(
        "Community Connectivity by Year (% papers containing ≥1 community concept)",
        fontsize=12,
        pad=12,
    )

    # Remove spines and gridlines
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Connectivity (%)", fontsize=10)

    plt.tight_layout()
    fig.savefig(str(output_path), dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Connectivity heatmap saved: %s", output_path)
