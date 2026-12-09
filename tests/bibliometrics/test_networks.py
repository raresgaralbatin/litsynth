"""Tests for litsynth.bibliometrics.networks and .main_path on hand-checked toy graphs."""

from __future__ import annotations

import math

import networkx as nx
import pandas as pd
import pytest

from litsynth.bibliometrics.config import BibliometricsConfig, Period
from litsynth.bibliometrics.main_path import (
    _condense_citation_cycles,
    calculate_splc_and_find_main_paths,
    count_optimal_paths,
    splc_path_bounds,
)
from litsynth.bibliometrics.networks import build_network_matrix


def _cfg(normalize: bool) -> BibliometricsConfig:
    return BibliometricsConfig(normalize_weights=normalize, time_periods=(Period(
        start=2000, end=2001, min_shared_refs=1, min_node_degree=1,
        min_cocitations=1, min_cocit_node_degree=1,
    ),))


@pytest.fixture
def exploded() -> pd.DataFrame:
    """p1 cites {a, b, c}, p2 cites {a, b}, p3 cites {c}."""
    rows = [("p1", "a"), ("p1", "b"), ("p1", "c"), ("p2", "a"), ("p2", "b"), ("p3", "c")]
    return pd.DataFrame(rows, columns=["paper_id", "ref_key"])


def _weights(edges: pd.DataFrame, column: str) -> dict[frozenset, float]:
    return {frozenset((s, t)): w for s, t, w in edges[["source", "target", column]].itertuples(
        index=False)}


class TestNetworkMatrix:
    def test_coupling_counts_shared_references(self, exploded: pd.DataFrame) -> None:
        edges = build_network_matrix(exploded, "coupling", cfg=_cfg(False))
        raw = _weights(edges, "weight_raw")
        assert raw == {frozenset({"p1", "p2"}): 2, frozenset({"p1", "p3"}): 1}

    def test_coupling_salton_cosine(self, exploded: pd.DataFrame) -> None:
        edges = build_network_matrix(exploded, "coupling", cfg=_cfg(True))
        w = _weights(edges, "weight")
        # shared / sqrt(len(refs_i) * len(refs_j))
        assert w[frozenset({"p1", "p2"})] == pytest.approx(2 / math.sqrt(3 * 2))
        assert w[frozenset({"p1", "p3"})] == pytest.approx(1 / math.sqrt(3 * 1))

    def test_cocitation_counts_citing_papers(self, exploded: pd.DataFrame) -> None:
        edges = build_network_matrix(exploded, "cocitation", cfg=_cfg(False))
        raw = _weights(edges, "weight_raw")
        assert raw == {frozenset({"a", "b"}): 2, frozenset({"a", "c"}): 1,
                       frozenset({"b", "c"}): 1}

    def test_unknown_mode_raises(self, exploded: pd.DataFrame) -> None:
        with pytest.raises(ValueError):
            build_network_matrix(exploded, "citation", cfg=_cfg(True))

    def test_empty_input(self) -> None:
        empty = pd.DataFrame(columns=["paper_id", "ref_key"])
        assert build_network_matrix(empty, cfg=_cfg(True)).empty


class TestMainPath:
    @pytest.fixture
    def diamond(self) -> nx.DiGraph:
        """a → b → d and a → c → d: two equally strong routes."""
        D = nx.DiGraph([("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")])
        nx.set_node_attributes(D, {"a": 0, "b": 0, "c": 1, "d": 1}, "cluster")
        return D

    def test_splc_values(self, diamond: nx.DiGraph) -> None:
        D, path, _ = calculate_splc_and_find_main_paths(diamond)
        # SPLC(u, v) = (routes into u, every node an origin) x (routes from v to a sink)
        assert nx.get_edge_attributes(D, "splc") == {
            ("a", "b"): 1, ("a", "c"): 1, ("b", "d"): 2, ("c", "d"): 2}
        assert path[0] == "a" and path[-1] == "d" and len(path) == 3

    def test_tied_optimal_routes_are_counted(self, diamond: nx.DiGraph) -> None:
        D, _, _ = calculate_splc_and_find_main_paths(diamond)
        B, F = splc_path_bounds(D)
        optimum = max(F[n] for n in D if D.in_degree(n) == 0)
        assert optimum == 3
        assert count_optimal_paths(D, B, F, optimum) == 2

    def test_cycle_condensed_to_earliest_paper(self) -> None:
        G = nx.DiGraph([("x", "y"), ("y", "x"), ("z", "x")])
        nx.set_node_attributes(G, {"x": 2001, "y": 2000, "z": 2005}, "year")
        DAG = _condense_citation_cycles(G)
        assert nx.is_directed_acyclic_graph(DAG)
        assert set(DAG.nodes) == {"y", "z"}       # y is the earliest member of {x, y}
        assert DAG.nodes["y"]["members"] == ["y", "x"]
