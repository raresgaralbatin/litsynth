"""Tests for src/litsynth/text_mining/cooccurrence.py.

spaCy is mocked via FakeCNLP (defined in tests/text_mining/conftest.py) so no
model download is required. All tests use the synthetic 10-paper corpus from
the local conftest.

Test coverage:
  - CooccurrenceSettings validation (valid + invalid keys)
  - ConceptExtractor.extract(): graph properties (nodes, edges, attributes)
  - ConceptExtractor._compute_pmi(): known PMI values, edge filtering
  - ConceptClustering.cluster(): partition coverage, connectivity table shape/values
  - save_outputs(): all six artifact files written to tmp_path
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from litsynth.ingestion.base import Paper, ProcessedCorpus
from litsynth.text_mining.cooccurrence import (
    ConceptClustering,
    ConceptExtractor,
    CooccurrenceResult,
    CooccurrenceSettings,
    save_outputs,
    top_k_neighbours_table,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_extractor(cooc_config, test_settings, fake_nlp):
    """Build a ConceptExtractor with a pre-injected fake spaCy model.

    Also pre-sets the corpus-proportional floors (`_eff_min_concept_freq`,
    `_eff_min_edge_weight`) that the Phase H refactor moved from class
    attributes into `extract()`-time state. Unit tests that exercise
    `_compute_pmi()` directly bypass `extract()`, so they need these
    attributes pre-populated to the values the test fixture's config
    implies (no corpus-scaling).
    """
    ext = ConceptExtractor(cooc_config, test_settings)
    ext._nlp = fake_nlp
    ext._eff_min_concept_freq = ext.config.min_concept_freq
    ext._eff_min_edge_weight = ext.config.min_edge_weight
    return ext


def make_clustering(cooc_config, test_settings):
    """Build a ConceptClustering instance."""
    return ConceptClustering(cooc_config, test_settings)


# ---------------------------------------------------------------------------
# CooccurrenceSettings validation
# ---------------------------------------------------------------------------


class TestCooccurrenceSettings:
    """Unit tests for the Pydantic settings model."""

    def test_valid_config_accepted(self, cooc_config):
        """All specified keys should parse without error."""
        cfg = CooccurrenceSettings.model_validate(cooc_config)
        assert cfg.window_size == 3
        assert cfg.min_concept_freq == 1
        assert cfg.min_edge_weight == 1
        assert cfg.max_concepts == 50
        assert cfg.top_n_per_community == 3
        assert cfg.louvain_resolution == 1.0

    def test_unknown_key_raises(self, cooc_config):
        """extra='forbid' must reject unknown YAML keys immediately."""
        bad_config = {**cooc_config, "typo_param": 99}
        with pytest.raises(Exception):  # pydantic.ValidationError
            CooccurrenceSettings.model_validate(bad_config)

    def test_defaults_apply(self):
        """Defaults should be usable without any explicit keys. Pinned to
        the Phase H corpus-proportional defaults (the `_pct` fields scale
        with n_docs at extract-time; the absolute floors below are the
        small-corpus guarantees)."""
        cfg = CooccurrenceSettings()
        assert cfg.window_size == 5
        assert cfg.min_concept_freq == 4    # Phase H raised this from 3 → 4
        assert cfg.min_concept_freq_pct == pytest.approx(0.002)
        assert cfg.min_edge_weight == 3
        assert cfg.min_edge_weight_pct == pytest.approx(0.001)
        assert cfg.min_pmi == 0.0
        assert cfg.max_concepts == 200


# ---------------------------------------------------------------------------
# ConceptExtractor — noun phrase extraction (mocked spaCy)
# ---------------------------------------------------------------------------


class TestConceptExtractor:
    """Tests for extract() and internal helpers."""

    def test_extract_returns_graph(self, cooc_config, test_settings, sample_corpus):
        """extract() must return a NetworkX Graph with ≥1 node and ≥1 edge."""
        from tests.text_mining.conftest import FakeCNLP

        ext = make_extractor(cooc_config, test_settings, FakeCNLP())
        graph = ext.extract(sample_corpus)

        assert isinstance(graph, nx.Graph)
        assert graph.number_of_nodes() >= 1
        assert graph.number_of_edges() >= 1

    def test_nodes_are_concept_strings(self, cooc_config, test_settings, sample_corpus):
        """All graph nodes must be strings from the corpus vocab."""
        from tests.text_mining.conftest import FakeCNLP

        ext = make_extractor(cooc_config, test_settings, FakeCNLP())
        graph = ext.extract(sample_corpus)

        vocab_set = set(sample_corpus.vocab)
        for node in graph.nodes():
            assert isinstance(node, str), f"Node {node!r} is not a string"
            assert node in vocab_set, f"Node {node!r} not in vocab"

    def test_node_has_document_frequency_attribute(
        self, cooc_config, test_settings, sample_corpus
    ):
        """Every node must carry a non-negative document_frequency attribute."""
        from tests.text_mining.conftest import FakeCNLP

        ext = make_extractor(cooc_config, test_settings, FakeCNLP())
        graph = ext.extract(sample_corpus)

        for node, data in graph.nodes(data=True):
            assert "document_frequency" in data, f"Node {node!r} missing document_frequency"
            assert data["document_frequency"] >= 0

    def test_edges_have_pmi_score(self, cooc_config, test_settings, sample_corpus):
        """All edges must carry a positive pmi_score attribute."""
        from tests.text_mining.conftest import FakeCNLP

        ext = make_extractor(cooc_config, test_settings, FakeCNLP())
        graph = ext.extract(sample_corpus)

        for u, v, data in graph.edges(data=True):
            assert "pmi_score" in data, f"Edge ({u}, {v}) missing pmi_score"
            assert data["pmi_score"] > 0, f"Edge ({u}, {v}) has non-positive PMI"

    def test_edges_have_raw_count(self, cooc_config, test_settings, sample_corpus):
        """All edges must carry a raw_count attribute >= 0."""
        from tests.text_mining.conftest import FakeCNLP

        ext = make_extractor(cooc_config, test_settings, FakeCNLP())
        graph = ext.extract(sample_corpus)

        for u, v, data in graph.edges(data=True):
            assert "raw_count" in data, f"Edge ({u}, {v}) missing raw_count"
            assert data["raw_count"] >= 0

    def test_max_concepts_cap_respected(
        self, cooc_config, test_settings, sample_corpus
    ):
        """Graph must not exceed max_concepts nodes."""
        from tests.text_mining.conftest import FakeCNLP

        ext = make_extractor(cooc_config, test_settings, FakeCNLP())
        graph = ext.extract(sample_corpus)

        assert graph.number_of_nodes() <= cooc_config["max_concepts"]

    def test_empty_corpus_raises(self, cooc_config, test_settings):
        """A corpus with no tokenized docs should raise ValueError."""
        from tests.text_mining.conftest import FakeCNLP

        empty_corpus = ProcessedCorpus(
            run_id="empty",
            papers=[Paper(uid="doi:empty_1", source_db="wos")],
            tokenized_docs={},
            vocab=[],
            config_path=Path("config/flow.yaml"),
            input_path=Path("data/raw/wos.xls"),
            created_at="2025-01-01T00:00:00+00:00",
        )
        ext = make_extractor(cooc_config, test_settings, FakeCNLP())
        with pytest.raises(ValueError, match="No concepts survived"):
            ext.extract(empty_corpus)


# ---------------------------------------------------------------------------
# ConceptExtractor — PMI computation (unit test with known values)
# ---------------------------------------------------------------------------


class TestComputePMI:
    """Unit tests for _compute_pmi() with hand-crafted inputs."""

    def _make_extractor(self, cooc_config, test_settings):
        from tests.text_mining.conftest import FakeCNLP

        return make_extractor(cooc_config, test_settings, FakeCNLP())

    def test_pmi_positive_for_frequent_pair(self, cooc_config, test_settings):
        """A pair that co-occurs more than expected by chance has positive PMI."""
        ext = self._make_extractor(cooc_config, test_settings)
        cfg = ext.config

        # Two concepts: "flow" (idx 0) and "challenge" (idx 1)
        # count(flow,challenge) = 5, count(flow) = 6, count(challenge) = 6
        # total_tokens = 12, total_pairs = 10
        concept_list = ["challenge", "flow"]
        token_counts: Counter = Counter({"challenge": 6, "flow": 6})
        total_tokens = 12
        total_pairs = 10.0
        cooc_dense = np.array([[0.0, 5.0], [5.0, 0.0]])

        pmi = ext._compute_pmi(
            cooc_dense, concept_list, token_counts, total_tokens, total_pairs, cfg
        )

        # PMI should be positive: co-occurrence is above chance
        assert pmi[0, 1] > 0
        assert pmi[1, 0] > 0  # symmetric
        assert pmi[0, 1] == pytest.approx(pmi[1, 0])

    def test_pmi_zero_for_below_min_edge_weight(self, cooc_config, test_settings):
        """Pairs with raw count < min_edge_weight get PMI=0.

        Phase H: `_compute_pmi()` reads `self._eff_min_edge_weight` (the
        runtime-resolved corpus-proportional floor), not `cfg.min_edge_weight`
        — so tests that override the threshold must set both."""
        ext = self._make_extractor(cooc_config, test_settings)
        cfg = CooccurrenceSettings.model_validate({**cooc_config, "min_edge_weight": 5})
        ext._eff_min_edge_weight = 5  # the runtime floor _compute_pmi actually reads

        concept_list = ["a", "b"]
        token_counts: Counter = Counter({"a": 10, "b": 10})
        # raw count = 3, but min_edge_weight = 5 → should be filtered
        cooc_dense = np.array([[0.0, 3.0], [3.0, 0.0]])

        pmi = ext._compute_pmi(
            cooc_dense, concept_list, token_counts, 20, 3.0, cfg
        )

        assert pmi[0, 1] == 0.0
        assert pmi[1, 0] == 0.0

    def test_pmi_matrix_is_symmetric(self, cooc_config, test_settings):
        """PMI matrix must be symmetric for all pairs."""
        ext = self._make_extractor(cooc_config, test_settings)
        cfg = ext.config

        concept_list = ["a", "b", "c"]
        token_counts: Counter = Counter({"a": 5, "b": 4, "c": 3})
        cooc_dense = np.array(
            [[0.0, 2.0, 2.0], [2.0, 0.0, 2.0], [2.0, 2.0, 0.0]]
        )

        pmi = ext._compute_pmi(
            cooc_dense, concept_list, token_counts, 12, 6.0, cfg
        )

        np.testing.assert_array_almost_equal(pmi, pmi.T)

    def test_pmi_empty_corpus(self, cooc_config, test_settings):
        """All-zero inputs must return all-zero PMI matrix without error."""
        ext = self._make_extractor(cooc_config, test_settings)
        cfg = ext.config

        concept_list = ["a", "b"]
        cooc_dense = np.zeros((2, 2))
        pmi = ext._compute_pmi(
            cooc_dense, concept_list, Counter(), 0, 0.0, cfg
        )

        assert pmi.shape == (2, 2)
        np.testing.assert_array_equal(pmi, np.zeros((2, 2)))

    def test_pmi_formula_manual(self, cooc_config, test_settings):
        """Verify PMI value against manual log2 calculation."""
        ext = self._make_extractor(cooc_config, test_settings)
        cfg = ext.config

        # P(a,b) = 4/8, P(a) = 5/10, P(b) = 5/10
        # PMI = log2((4/8) / (5/10 * 5/10)) = log2(0.5 / 0.25) = log2(2) = 1.0
        concept_list = ["a", "b"]
        token_counts: Counter = Counter({"a": 5, "b": 5})
        cooc_dense = np.array([[0.0, 4.0], [4.0, 0.0]])

        pmi = ext._compute_pmi(
            cooc_dense, concept_list, token_counts, 10, 8.0, cfg
        )

        expected = math.log2((4.0 / 8.0) / ((5.0 / 10.0) * (5.0 / 10.0)))
        assert pmi[0, 1] == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# ConceptClustering
# ---------------------------------------------------------------------------


class TestConceptClustering:
    """Tests for cluster(), connectivity table, and community summaries."""

    def _run_pipeline(self, cooc_config, test_settings, sample_corpus, tmp_path):
        """Helper: run full extraction + clustering pipeline."""
        from tests.text_mining.conftest import FakeCNLP

        ext = make_extractor(cooc_config, test_settings, FakeCNLP())
        graph = ext.extract(sample_corpus)

        clustering = make_clustering(cooc_config, test_settings)
        out_dir = tmp_path / "cooccurrence"
        result = clustering.cluster(graph, sample_corpus, "test_run", out_dir)
        return result

    def test_result_is_cooccurrence_result(
        self, cooc_config, test_settings, sample_corpus, tmp_path
    ):
        """cluster() must return a CooccurrenceResult."""
        result = self._run_pipeline(cooc_config, test_settings, sample_corpus, tmp_path)
        assert isinstance(result, CooccurrenceResult)

    def test_partition_covers_all_graph_nodes(
        self, cooc_config, test_settings, sample_corpus, tmp_path
    ):
        """Every graph node must have an entry in the partition dict."""
        result = self._run_pipeline(cooc_config, test_settings, sample_corpus, tmp_path)
        graph_nodes = set(result.graph.nodes())
        partition_nodes = set(result.partition.keys())
        assert graph_nodes == partition_nodes

    def test_community_ids_are_integers(
        self, cooc_config, test_settings, sample_corpus, tmp_path
    ):
        """All community IDs in partition must be integers."""
        result = self._run_pipeline(cooc_config, test_settings, sample_corpus, tmp_path)
        for node, comm_id in result.partition.items():
            assert isinstance(comm_id, int), f"Community id for {node!r} is not int"

    def test_community_names_keyed_by_community_ids(
        self, cooc_config, test_settings, sample_corpus, tmp_path
    ):
        """community_names keys must match unique partition values."""
        result = self._run_pipeline(cooc_config, test_settings, sample_corpus, tmp_path)
        assert set(result.community_names.keys()) == set(result.partition.values())

    def test_connectivity_df_shape(
        self, cooc_config, test_settings, sample_corpus, tmp_path
    ):
        """Connectivity table rows = years in corpus, cols = communities."""
        result = self._run_pipeline(cooc_config, test_settings, sample_corpus, tmp_path)
        df = result.connectivity_df

        expected_years = sorted(
            {p.year for p in sample_corpus.papers if p.year is not None}
        )
        expected_cols = len(result.community_names)

        assert list(df.index) == expected_years
        assert df.shape[1] == expected_cols

    def test_connectivity_values_in_0_100(
        self, cooc_config, test_settings, sample_corpus, tmp_path
    ):
        """All connectivity values must be in [0, 100]."""
        result = self._run_pipeline(cooc_config, test_settings, sample_corpus, tmp_path)
        df = result.connectivity_df

        assert (df.values >= 0).all(), "Negative connectivity value found"
        assert (df.values <= 100).all(), "Connectivity value > 100 found"

    def test_community_summaries_structure(
        self, cooc_config, test_settings, sample_corpus, tmp_path
    ):
        """Each community summary must have the required keys."""
        result = self._run_pipeline(cooc_config, test_settings, sample_corpus, tmp_path)
        required_keys = {"id", "name", "size", "top_concepts", "mean_pmi", "doc_coverage_pct"}

        for summary in result.community_summaries:
            missing = required_keys - set(summary.keys())
            assert not missing, f"Summary missing keys: {missing}"

    def test_community_summaries_count_matches_partition(
        self, cooc_config, test_settings, sample_corpus, tmp_path
    ):
        """Number of summaries must equal number of distinct communities."""
        result = self._run_pipeline(cooc_config, test_settings, sample_corpus, tmp_path)
        n_communities = len(set(result.partition.values()))
        assert len(result.community_summaries) == n_communities

    def test_doc_coverage_pct_in_0_100(
        self, cooc_config, test_settings, sample_corpus, tmp_path
    ):
        """doc_coverage_pct in every summary must be in [0, 100]."""
        result = self._run_pipeline(cooc_config, test_settings, sample_corpus, tmp_path)
        for summary in result.community_summaries:
            assert 0.0 <= summary["doc_coverage_pct"] <= 100.0


# ---------------------------------------------------------------------------
# save_outputs
# ---------------------------------------------------------------------------


class TestSaveOutputs:
    """Tests for the output artifact writer."""

    def _make_minimal_result(
        self, cooc_config, test_settings, sample_corpus, tmp_path
    ) -> CooccurrenceResult:
        """Run the full pipeline and return result pointed at tmp_path."""
        from tests.text_mining.conftest import FakeCNLP

        ext = make_extractor(cooc_config, test_settings, FakeCNLP())
        graph = ext.extract(sample_corpus)

        clustering = make_clustering(cooc_config, test_settings)
        out_dir = tmp_path / "cooccurrence_outputs"
        result = clustering.cluster(graph, sample_corpus, "test_save_run", out_dir)
        return result

    def test_all_files_created(
        self, cooc_config, test_settings, sample_corpus, tmp_path
    ):
        """save_outputs() must create all expected artifact files.

        Updated 2026-06-21: connectivity_table.csv and connectivity_heatmap.png
        are no longer generated (supervisor decision); see
        src/litsynth/text_mining/cooccurrence.py::save_outputs for the rationale.
        connectivity_table.parquet stays because the temporal track reads it.
        """
        result = self._make_minimal_result(
            cooc_config, test_settings, sample_corpus, tmp_path
        )
        save_outputs(result)

        out_dir = result.output_dir
        expected = [
            "concept_network.gexf",
            "concept_network.json",
            "community_summary.json",
            "connectivity_table.parquet",
        ]
        for fname in expected:
            fpath = out_dir / fname
            assert fpath.exists(), f"Expected output file not found: {fname}"
            assert fpath.stat().st_size > 0, f"Output file is empty: {fname}"

    def test_gexf_is_valid_xml(
        self, cooc_config, test_settings, sample_corpus, tmp_path
    ):
        """GEXF file must be parseable XML."""
        import xml.etree.ElementTree as ET

        result = self._make_minimal_result(
            cooc_config, test_settings, sample_corpus, tmp_path
        )
        save_outputs(result)

        gexf_path = result.output_dir / "concept_network.gexf"
        tree = ET.parse(str(gexf_path))  # raises on invalid XML
        assert tree is not None

    def test_json_has_nodes_and_links_keys(
        self, cooc_config, test_settings, sample_corpus, tmp_path
    ):
        """Node-link JSON must have 'nodes' and an edges top-level key.

        NetworkX ≥3.4 uses 'edges' (was 'links' in older versions); accept both.
        """
        result = self._make_minimal_result(
            cooc_config, test_settings, sample_corpus, tmp_path
        )
        save_outputs(result)

        json_path = result.output_dir / "concept_network.json"
        data = json.loads(json_path.read_text(encoding="utf-8"))
        assert "nodes" in data
        # NetworkX >= 3.4 renamed 'links' to 'edges' in node_link_data output
        assert "links" in data or "edges" in data

    def test_community_summary_json_is_list(
        self, cooc_config, test_settings, sample_corpus, tmp_path
    ):
        """community_summary.json must be a JSON list."""
        result = self._make_minimal_result(
            cooc_config, test_settings, sample_corpus, tmp_path
        )
        save_outputs(result)

        summary_path = result.output_dir / "community_summary.json"
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        assert isinstance(data, list)
        assert len(data) > 0

    # test_csv_readable_as_dataframe removed 2026-06-21 along with the CSV
    # output itself. The Parquet equivalent is covered by
    # test_parquet_readable_as_dataframe below.

    def test_parquet_readable_as_dataframe(
        self, cooc_config, test_settings, sample_corpus, tmp_path
    ):
        """connectivity_table.parquet must be readable and contain a 'year' column."""
        result = self._make_minimal_result(
            cooc_config, test_settings, sample_corpus, tmp_path
        )
        save_outputs(result)

        parquet_path = result.output_dir / "connectivity_table.parquet"
        df = pd.read_parquet(parquet_path)
        assert "year" in df.columns
        # Shape: rows same as original df (year becomes a column)
        assert len(df) == len(result.connectivity_df)

    def test_html_contains_network_content(
        self, cooc_config, test_settings, sample_corpus, tmp_path, monkeypatch
    ):
        """concept_network.html must be a non-empty HTML file.

        ``save_outputs`` calls ``_build_pyvis_html`` with its production
        default ``min_community_size=5``, which filters out every community
        in this 3-concept synthetic corpus and writes nothing. We exercise
        the writer directly with a permissive threshold so the test still
        catches HTML-output regressions on small fixtures.
        """
        from litsynth.text_mining.cooccurrence import _build_pyvis_html

        result = self._make_minimal_result(
            cooc_config, test_settings, sample_corpus, tmp_path
        )
        result.output_dir.mkdir(parents=True, exist_ok=True)
        html_path = result.output_dir / "concept_network.html"
        monkeypatch.chdir(tmp_path)   # pyvis copies its JS bundle to ./lib
        _build_pyvis_html(result, html_path, min_community_size=1)

        content = html_path.read_text(encoding="utf-8")
        assert "<html" in content.lower() or "<!DOCTYPE" in content


def test_tied_neighbours_fall_alike_on_every_platform() -> None:
    # Similarities of "a": b 0.5, c 0.5, d 0.9. Best first is d; the tied pair is listed
    # from the later column, the order of the reported runs.
    cosine = np.array([[1.0, 0.5, 0.5, 0.9], [0.5, 1.0, 0.0, 0.0],
                       [0.5, 0.0, 1.0, 0.0], [0.9, 0.0, 0.0, 1.0]])
    table = top_k_neighbours_table(cosine, ["a", "b", "c", "d"], k=3)
    assert table.loc[table["concept"] == "a", "neighbour"].tolist() == ["d", "c", "b"]
