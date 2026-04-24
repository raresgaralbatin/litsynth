"""Re-render the pyvis HTML and PNG heatmap for an existing cooccurrence run.

Reads the saved GEXF + connectivity_table.parquet + community_summary.json
from data/outputs/{run_id}/cooccurrence/ and re-runs only the visualization
writers. Useful when only the visual code in cooccurrence.py changes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.text_mining.cooccurrence import (
    CooccurrenceResult,
    _build_pyvis_html,
    _build_connectivity_heatmap,
)


def main(run_id: str) -> None:
    base = project_root / "data" / "outputs" / run_id / "cooccurrence"
    if not base.exists():
        raise SystemExit(f"No cooccurrence outputs at {base}")

    graph = nx.read_gexf(str(base / "concept_network.gexf"))
    summaries = json.loads((base / "community_summary.json").read_text())
    conn_df = pd.read_parquet(base / "connectivity_table.parquet").set_index("year")

    # rebuild partition + community_names from summaries
    partition: dict[str, int] = {}
    community_names: dict[int, str] = {}
    for s in summaries:
        cid = int(s["id"])
        community_names[cid] = s["name"]
        # member assignments not in summaries — recover by node→community attribute on graph
    # GEXF stores node attributes; the partition is recoverable from node "community" attr
    # but our save_outputs() doesn't record it. Recover from summary "top_concepts" + cluster
    # the rest by Louvain again on the loaded graph:
    try:
        import community as community_louvain
        partition = community_louvain.best_partition(
            graph, weight="pmi_score", random_state=42
        )
        # Rebuild community_names by max-degree node (matches src logic)
        from collections import Counter
        community_ids = sorted(set(partition.values()))
        community_names = {}
        for cid in community_ids:
            members = [n for n, c in partition.items() if c == cid]
            sub = graph.subgraph(members)
            wd = dict(sub.degree(weight="pmi_score"))
            community_names[cid] = max(wd, key=wd.__getitem__) if wd else f"c{cid}"
    except ImportError:
        # fallback: assign every node to its summary "top_concepts" community
        for s in summaries:
            for c in s["top_concepts"]:
                partition[c] = int(s["id"])

    result = CooccurrenceResult(
        graph=graph,
        partition=partition,
        community_names=community_names,
        connectivity_df=conn_df,
        community_summaries=summaries,
        run_id=run_id,
        output_dir=base,
    )

    html_path = base / "concept_network.html"
    _build_pyvis_html(result, html_path)
    print(f"Re-rendered: {html_path}")

    heatmap_path = base / "connectivity_heatmap.png"
    _build_connectivity_heatmap(conn_df, heatmap_path)
    print(f"Re-rendered: {heatmap_path}")


if __name__ == "__main__":
    rid = sys.argv[1] if len(sys.argv) > 1 else "c458b5e77c57"
    main(rid)
