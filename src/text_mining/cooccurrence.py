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
  Wilden et al. (2018), "Exploring Potential and Realized Absorptive Capacity
  as Complementary Drivers of Entrepreneurial Success", MIS Quarterly (Appendix A2, A5).
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from src.config import Settings
    from src.ingestion.base import ProcessedCorpus

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration schema
# ---------------------------------------------------------------------------


class CooccurrenceSettings(BaseModel):
    """Validated hyperparameters for the co-occurrence pipeline.

    Loaded from config/models/cooccurrence.yaml via model_validate().
    extra='forbid' catches typos in the YAML keys immediately.
    """

    model_config = ConfigDict(extra="forbid")

    window_size: int = 5
    min_concept_freq: int = 3
    min_pmi: float = 0.0
    min_edge_weight: int = 2
    max_concepts: int = 300
    top_n_per_community: int = 10
    louvain_resolution: float = 1.0


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class CooccurrenceResult:
    """Output of the full co-occurrence pipeline.

    Carries the graph, partition, community metadata, and connectivity table.
    Plain dataclass — no validation overhead for internal intermediate data.
    """

    graph: nx.Graph                             # full PMI-weighted concept graph
    partition: dict[str, int]                   # concept → community_id
    community_names: dict[int, str]             # community_id → display name (top node)
    connectivity_df: pd.DataFrame               # rows=years, cols=community names, vals=%
    community_summaries: list[dict[str, Any]]   # per-community stats + top concepts
    run_id: str
    output_dir: Path = field(default_factory=lambda: Path("."))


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

    def __init__(self, cooc_config: dict[str, Any], settings: "Settings") -> None:
        """Initialise with raw config dict and global settings.

        Args:
            cooc_config: Parsed content of config/models/cooccurrence.yaml.
            settings: Global Settings (paths, spaCy model names, seed).
        """
        self.config = CooccurrenceSettings.model_validate(cooc_config)
        self.settings = settings
        self._nlp: Any | None = None  # lazy-loaded spaCy model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, corpus: "ProcessedCorpus") -> nx.Graph:
        """Run the full extraction pipeline and return a concept graph.

        Args:
            corpus: ProcessedCorpus from the preprocessing pipeline.

        Returns:
            Undirected weighted NetworkX graph. Nodes are concept strings.
            Edges carry pmi_score and raw_count attributes.
        """
        cfg = self.config

        # Step 1 — extract noun phrase concepts from raw abstracts
        logger.info(
            "Step 1: extracting noun phrase concepts from %d abstracts…",
            len(corpus.papers),
        )
        concept_doc_freq = self._extract_noun_phrases(corpus)
        logger.info(
            "  %d candidate noun phrases before frequency filter.",
            len(concept_doc_freq),
        )

        # Filter by minimum document frequency
        concept_doc_freq = {
            c: f for c, f in concept_doc_freq.items() if f >= cfg.min_concept_freq
        }
        logger.info(
            "  %d concepts after min_concept_freq=%d filter.",
            len(concept_doc_freq),
            cfg.min_concept_freq,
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

        # Step 3 — PMI weighting
        logger.info(
            "Step 3: computing PMI weights (min_pmi=%.2f, min_edge_weight=%d)…",
            cfg.min_pmi,
            cfg.min_edge_weight,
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
    # Step 1 — noun phrase extraction
    # ------------------------------------------------------------------

    def _extract_noun_phrases(self, corpus: "ProcessedCorpus") -> dict[str, int]:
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
        """Compute the PMI matrix from the raw co-occurrence matrix.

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

        The result is a symmetric dense matrix (concepts are few, ≤300).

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

        for i in range(n):
            for j in range(i + 1, n):  # upper triangle only; symmetrise at end
                count_ij = cooc_dense[i, j]
                if count_ij < cfg.min_edge_weight:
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
        """Load preferred spaCy model, falling back through the configured chain.

        Tries spacy_model first, then each entry in spacy_fallback_models in order.
        Parser is kept enabled — spaCy requires the dep parser for noun_chunks.
        Only NER is disabled (unused here and expensive to run).
        """
        import spacy

        primary = self.settings.preprocessing.spacy_model
        fallbacks = self.settings.preprocessing.spacy_fallback_models
        # Parser must stay enabled: noun_chunks depends on dependency parse.
        disabled = ["ner"]

        for name in [primary, *fallbacks]:
            try:
                model = spacy.load(name, disable=disabled)
                if name == primary:
                    logger.info("Loaded spaCy model: %s", name)
                else:
                    logger.warning(
                        "spaCy model %r not found, using fallback: %s", primary, name
                    )
                return model
            except OSError:
                continue

        all_candidates = [primary, *fallbacks]
        raise RuntimeError(
            f"No spaCy model available. Tried: {all_candidates}\n"
            f"Install the fallback with: python -m spacy download {fallbacks[-1]}"
        )


# ---------------------------------------------------------------------------
# ConceptClustering
# ---------------------------------------------------------------------------


class ConceptClustering:
    """Applies Louvain community detection and computes connectivity scores.

    Step 1 — Louvain community detection on the PMI-weighted graph.
    Step 2 — Per-year connectivity scoring (Wilden Appendix A5 replication).
    Step 3 — Community summary generation.
    """

    def __init__(self, cooc_config: dict[str, Any], settings: "Settings") -> None:
        """Initialise with raw config dict and global settings."""
        self.config = CooccurrenceSettings.model_validate(cooc_config)
        self.settings = settings

    def cluster(
        self,
        graph: nx.Graph,
        corpus: "ProcessedCorpus",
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
        # Step 1 — Louvain community detection
        logger.info("Step 1 (clustering): running Louvain community detection…")
        partition, community_names = self._run_louvain(graph)
        n_communities = len(set(partition.values()))
        logger.info("  %d communities found.", n_communities)

        # Log community sizes
        size_counts: Counter = Counter(partition.values())
        for comm_id, name in community_names.items():
            logger.info(
                "  Community %d (%r): %d concepts.",
                comm_id,
                name,
                size_counts[comm_id],
            )

        # Step 2 — connectivity scoring
        logger.info("Step 2 (clustering): computing per-year connectivity scores…")
        connectivity_df = self._compute_connectivity(corpus, partition, community_names)
        logger.info(
            "  Connectivity table: %d years × %d communities.",
            len(connectivity_df),
            len(connectivity_df.columns),
        )

        # Step 3 — community summaries
        logger.info("Step 3 (clustering): generating community summaries…")
        summaries = self._summarize_communities(
            graph, partition, community_names, corpus
        )

        return CooccurrenceResult(
            graph=graph,
            partition=partition,
            community_names=community_names,
            connectivity_df=connectivity_df,
            community_summaries=summaries,
            run_id=run_id,
            output_dir=output_dir,
        )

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
        corpus: "ProcessedCorpus",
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

    # ------------------------------------------------------------------
    # Step 3 — community summaries
    # ------------------------------------------------------------------

    def _summarize_communities(
        self,
        graph: nx.Graph,
        partition: dict[str, int],
        community_names: dict[int, str],
        corpus: "ProcessedCorpus",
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

            summaries.append(
                {
                    "id": comm_id,
                    "name": community_names[comm_id],
                    "size": len(members),
                    "top_concepts": top_concepts,
                    "mean_pmi": round(mean_pmi, 4),
                    "doc_coverage_pct": doc_coverage_pct,
                }
            )

        return summaries


# ---------------------------------------------------------------------------
# Output artifact writers
# ---------------------------------------------------------------------------


def save_outputs(result: CooccurrenceResult) -> None:
    """Write all co-occurrence output artifacts to result.output_dir.

    Files written:
      concept_network.gexf         — NetworkX graph for Gephi import
      concept_network.json         — node-link JSON for programmatic use
      community_summary.json       — community names, top concepts, stats
      connectivity_table.csv       — Wilden A5 replication table
      connectivity_table.parquet   — same, for downstream use
      concept_network.html         — interactive pyvis visualization
      connectivity_heatmap.png     — static matplotlib figure

    Args:
        result: CooccurrenceResult from ConceptClustering.cluster().
    """
    out_dir = result.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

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

    # --- connectivity table CSV ---
    csv_path = out_dir / "connectivity_table.csv"
    result.connectivity_df.to_csv(csv_path, index_label="year")
    logger.info("Saved connectivity table CSV: %s", csv_path)

    # --- connectivity table Parquet ---
    parquet_path = out_dir / "connectivity_table.parquet"
    df_reset = result.connectivity_df.copy()
    df_reset.index.name = "year"
    df_reset.reset_index().to_parquet(parquet_path, index=False)
    logger.info("Saved connectivity table Parquet: %s", parquet_path)

    # --- pyvis HTML ---
    html_path = out_dir / "concept_network.html"
    _build_pyvis_html(result, html_path)
    logger.info("Saved pyvis HTML: %s", html_path)

    # --- connectivity heatmap PNG ---
    heatmap_path = out_dir / "connectivity_heatmap.png"
    _build_connectivity_heatmap(result.connectivity_df, heatmap_path)
    logger.info("Saved heatmap PNG: %s", heatmap_path)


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

    title = (
        f"Concept co-occurrence network — {len(visible_nodes)} of {N_full} concepts, "
        f"{K_visible} thematic communities"
    )
    net = Network(
        height="800px",
        width="100%",
        bgcolor="#ffffff",
        font_color="#1a1a1a",
        heading=title,
        notebook=False,
    )

    # Stronger repulsion + longer springs → cleaner community separation.
    net.set_options("""
    {
      "physics": {
        "enabled": true,
        "barnesHut": {
          "gravitationalConstant": -8000,
          "centralGravity": 0.25,
          "springLength": 180,
          "springConstant": 0.03,
          "damping": 0.5,
          "avoidOverlap": 0.6
        },
        "solver": "barnesHut",
        "stabilization": {"iterations": 250, "fit": true},
        "minVelocity": 0.5
      },
      "interaction": {
        "hover": true,
        "navigationButtons": true,
        "tooltipDelay": 100
      },
      "edges": {
        "smooth": {"type": "continuous"},
        "selectionWidth": 2
      },
      "nodes": {
        "borderWidth": 1,
        "shadow": false,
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
        net.add_node(
            node,
            label=node,
            color=color,
            size=float(size),
            title=(
                f"<b>{node}</b><br>doc_freq = {doc_freq}<br>"
                f"community = {comm_label}"
            ),
            group=str(comm_id),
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
        legend_html += (
            "<span style=\"display:inline-flex;align-items:center;"
            "font-size:13px;color:#1a1a1a;\">"
            f"<span style=\"display:inline-block;width:14px;height:14px;"
            f"background:{color};border:1px solid #888;margin-right:6px;"
            "border-radius:3px;\"></span>"
            f"<b>{name}</b><span style=\"color:#888;margin-left:5px;\">"
            f"({size} concepts)</span></span>"
        )
    legend_html += "</div></div>"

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
