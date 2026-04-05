import re
import math
import unicodedata

SURNAME_PREFIXES = {
    "von", "van", "der", "den", "de", "del", "della", "di", "da",
    "dos", "das", "du", "la", "le", "el", "al", "bin", "ibn"
}

AUTHOR_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
from collections import Counter, defaultdict
from itertools import combinations

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# --------------------------------------------------
# Konfiguration
# --------------------------------------------------
FILE_PATH = "data/Web of Science_09012026.xls"
CITED_REF_COL = "Cited References"
TITLE_COL = "Article Title"
UT_COL = "UT (Unique WOS ID)"
DOI_COL = "DOI"

EDGE_OUT = "bibliographic_coupling_edgelist.csv"
PAPER_REF_OUT = "paper_reference_map.csv"
NODE_OUT = "bibliographic_coupling_nodes.csv"
GEXF_OUT = "bibliographic_coupling_network.gexf"
PLOT_OUT = "bibliographic_coupling_network.png"

# --------------------------------------------------
# Netzwerk-Parameter
# --------------------------------------------------
MIN_SHARED_REFS = 5            # höherer Schwellwert für Kanten
MIN_COMPONENT_SIZE = 5         # nur Komponenten ab dieser Größe im Plot zeigen
MAX_REF_FREQUENCY = 10         # hochfrequente Referenzen entfernen
FIGSIZE = (16, 12)
LAYOUT_SEED = 42
LABEL_TOP_N = 10               # weniger Labels
EDGE_WIDTH_BASE = 0.2
NODE_SIZE_BASE = 40

# --------------------------------------------------
# Normalisierung
# --------------------------------------------------
def normalize_text(text: str) -> str:
    """Kleinschreibung, Akzententfernung, Leerzeichenbereinigung."""
    text = str(text)
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def normalize_author(author: str) -> str:
    """
    Beispiel:
    'AHMED S', 'Ahmed Sara', 'Ahmed S.' -> 'ahmed|s'

    Zusätzliche Heuristiken:
    - entfernt Klammern/Sonderzeichen/Mehrfachleerzeichen
    - ignoriert 'et al'
    - entfernt Suffixe wie Jr, Sr, II, III
    - unterstützt mehrteilige Nachnamen mit häufigen Präfixen
    """
    author = normalize_text(author)

    # eckige Klammern für [Anonymous] zunächst erhalten, andere Klammern entfernen
    author = re.sub(r"[(){}]", " ", author)
    author = author.replace(".", " ")

    # 'et al' am Ende oder als Token entfernen
    author = re.sub(r"\bet\s+al\b", " ", author, flags=re.I)

    # nur zulässige Zeichen behalten
    author = re.sub(r"[^a-z0-9\s\-\[\]]", " ", author)
    author = re.sub(r"\s+", " ", author).strip()

    if author.startswith("[") and author.endswith("]"):
        author = author[1:-1].strip()

    if not author:
        return ""

    parts = [p for p in author.split() if p]
    if not parts:
        return ""

    # Suffixe am Ende entfernen: Jr, Sr, II, III, ...
    while parts and parts[-1] in AUTHOR_SUFFIXES:
        parts.pop()

    if not parts:
        return ""

    # anonyme Autoren verwerfen
    if len(parts) == 1 and (parts[0].startswith("anonymous") or parts[0].startswith("anon")):
        return ""

    # mehrteilige Nachnamen mit Präfixen wie 'von Hippel', 'de Vries'
    surname_parts = [parts[0]]
    idx = 1
    while idx < len(parts) and parts[idx - 1] in SURNAME_PREFIXES:
        surname_parts.append(parts[idx])
        idx += 1

    # falls das erste Token selbst ein Präfix ist und ein weiteres Token folgt
    if parts[0] in SURNAME_PREFIXES and len(parts) >= 2:
        surname_parts = [parts[0], parts[1]]
        idx = 2
        while idx < len(parts) and parts[idx - 1] in SURNAME_PREFIXES:
            surname_parts.append(parts[idx])
            idx += 1

    surname = "-".join(surname_parts)

    given_parts = parts[idx:]
    initials = "".join(p[0] for p in given_parts if p)

    key = f"{surname}|{initials}".strip("|")
    if key.startswith("anonymous") or key.startswith("anon"):
        return ""
    return key

def normalize_source(text: str) -> str:
    """Bereinigt Titel-/Quellfeld für Fallback-Matching."""
    text = normalize_text(text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\bdoi\b.*$", "", text)
    text = re.sub(r"[^a-z0-9\s\-&:/]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# --------------------------------------------------
# Referenzschlüssel
# --------------------------------------------------
def extract_doi(ref: str) -> str | None:
    ref = str(ref)

    match = re.search(
        r'(?:https?://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/[^\s,\];<>\}"]+)',
        ref,
        flags=re.I
    )
    if not match:
        return None

    doi = match.group(1).lower().strip(" [](){}<>.,;:'\"")
    return doi or None

def make_reference_key(ref: str, stats: Counter) -> str | None:
    """
    Priorität:
    1) DOI
    2) Fallback über Autor + Jahr + erstes Inhaltsfeld (+ optional Volume/Page)
    """
    ref = str(ref).strip()
    if not ref:
        return None

    stats["total_refs"] += 1

    doi = extract_doi(ref)
    if doi:
        stats["doi_refs"] += 1
        return f"doi:{doi}"

    parts = [p.strip() for p in ref.split(",") if p.strip()]
    if len(parts) < 3:
        stats["discarded_refs"] += 1
        return None

    author = normalize_author(parts[0])
    if not author:
        stats["discarded_refs"] += 1
        return None

    year_match = re.search(r"\b(19|20)\d{2}\b", " | ".join(parts[:4]))
    year = year_match.group(0) if year_match else None
    if not year:
        stats["discarded_refs"] += 1
        return None

    source = normalize_source(parts[2])
    if not source:
        stats["discarded_refs"] += 1
        return None

    volume = ""
    page = ""

    for part in parts:
        v_match = re.match(r"^\s*V\s*([A-Za-z0-9\-.]+)\s*$", part, flags=re.I)
        if v_match:
            volume = normalize_text(v_match.group(1))

        p_match = re.match(r"^\s*P\s*([A-Za-z0-9\-.]+)\s*$", part, flags=re.I)
        if p_match:
            page = normalize_text(p_match.group(1))

    stats["fallback_refs"] += 1

    extra = f"|{volume}|{page}" if (volume or page) else ""
    return f"fallback:{author}|{year}|{source}{extra}"

def parse_cited_references(cell: str, stats: Counter) -> set[str]:
    """Parst eine WOS-Zelle in eine Menge eindeutiger Referenzschlüssel."""
    if pd.isna(cell) or not isinstance(cell, str) or not cell.strip():
        return set()

    return {
        key
        for raw_ref in cell.split(";")
        if (key := make_reference_key(raw_ref, stats)) is not None
    }

# --------------------------------------------------
# Pipeline-Schritte
# --------------------------------------------------
def load_wos_data(file_path: str) -> pd.DataFrame:
    df = pd.read_excel(file_path)

    if CITED_REF_COL not in df.columns:
        raise ValueError(f"Spalte '{CITED_REF_COL}' fehlt im DataFrame.")

    if UT_COL in df.columns:
        df["paper_id"] = df[UT_COL].astype("string")
        df["paper_id"] = df["paper_id"].fillna(
            pd.Series(df.index.astype(str), index=df.index, dtype="string")
        )
    else:
        df["paper_id"] = pd.Series(df.index.astype(str), index=df.index, dtype="string")

    return df

def build_reference_sets(df: pd.DataFrame) -> tuple[pd.DataFrame, Counter]:
    stats = Counter()
    df = df.copy()
    df["ref_keys"] = df[CITED_REF_COL].apply(lambda x: parse_cited_references(x, stats))
    df["n_ref_keys"] = df["ref_keys"].apply(len)
    return df, stats

def build_inverted_index(
    df: pd.DataFrame,
    max_ref_frequency: int | None = None
) -> tuple[dict[str, set[str]], Counter]:
    inverted_index = defaultdict(set)

    for paper_id, ref_keys in df[["paper_id", "ref_keys"]].itertuples(index=False):
        pid = str(paper_id)
        for ref in ref_keys:
            inverted_index[ref].add(pid)

    filter_stats = Counter()
    filter_stats["unique_refs_before_filter"] = len(inverted_index)

    if max_ref_frequency is not None:
        removed_refs = {
            ref: papers for ref, papers in inverted_index.items()
            if len(papers) > max_ref_frequency
        }
        kept_refs = {
            ref: papers for ref, papers in inverted_index.items()
            if len(papers) <= max_ref_frequency
        }

        filter_stats["removed_high_freq_refs"] = len(removed_refs)
        filter_stats["unique_refs_after_filter"] = len(kept_refs)

        return dict(kept_refs), filter_stats

    filter_stats["removed_high_freq_refs"] = 0
    filter_stats["unique_refs_after_filter"] = len(inverted_index)
    return dict(inverted_index), filter_stats

def build_paper_metadata(df: pd.DataFrame) -> dict[str, dict]:
    meta = {}
    for _, row in df.iterrows():
        pid = str(row["paper_id"])
        meta[pid] = {
            "title": row[TITLE_COL] if TITLE_COL in df.columns else None,
            "doi": row[DOI_COL] if DOI_COL in df.columns else None,
            "n_refs": row["n_ref_keys"],
        }
    return meta

def build_coupling_edgelist(
    inverted_index: dict[str, set[str]],
    paper_meta: dict[str, dict]
) -> pd.DataFrame:
    coupling_counts = defaultdict(int)

    for citing_papers in inverted_index.values():
        if len(citing_papers) < 2:
            continue
        for p1, p2 in combinations(sorted(citing_papers), 2):
            coupling_counts[(p1, p2)] += 1

    rows = []
    for (p1, p2), weight in coupling_counts.items():
        m1 = paper_meta[p1]
        m2 = paper_meta[p2]

        rows.append({
            "source": p1,
            "target": p2,
            "source_title": m1["title"],
            "target_title": m2["title"],
            "source_doi": m1["doi"],
            "target_doi": m2["doi"],
            "source_n_refs": m1["n_refs"],
            "target_n_refs": m2["n_refs"],
            "weight": weight,
        })

    if not rows:
        return pd.DataFrame()

    return (
        pd.DataFrame(rows)
        .sort_values(by=["weight", "source", "target"], ascending=[False, True, True])
        .reset_index(drop=True)
    )

def build_paper_reference_map(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for paper_id, ref_keys in df[["paper_id", "ref_keys"]].itertuples(index=False):
        pid = str(paper_id)
        for ref in sorted(ref_keys):
            rows.append({"paper_id": pid, "ref_key": ref})
    return pd.DataFrame(rows)

def build_node_table(df: pd.DataFrame) -> pd.DataFrame:
    nodes = pd.DataFrame({"paper_id": df["paper_id"].astype(str)})
    if TITLE_COL in df.columns:
        nodes["title"] = df[TITLE_COL]
    if DOI_COL in df.columns:
        nodes["doi"] = df[DOI_COL]
    nodes["n_refs"] = df["n_ref_keys"]
    return nodes

# --------------------------------------------------
# Netzwerk / Cluster
# --------------------------------------------------
def build_network_from_edgelist(
    bc_df: pd.DataFrame,
    nodes_df: pd.DataFrame,
    min_shared_refs: int = 2
) -> nx.Graph:
    G = nx.Graph()

    # Knoten anlegen
    for _, row in nodes_df.iterrows():
        attrs = row.dropna().to_dict()
        pid = str(attrs.pop("paper_id"))
        G.add_node(pid, **attrs)

    # Kanten anlegen
    filtered = bc_df[bc_df["weight"] >= min_shared_refs].copy()

    for _, row in filtered.iterrows():
        G.add_edge(
            str(row["source"]),
            str(row["target"]),
            weight=int(row["weight"])
        )

    # isolierte Knoten entfernen
    isolates = list(nx.isolates(G))
    G.remove_nodes_from(isolates)

    return G

def annotate_clusters(G: nx.Graph) -> tuple[nx.Graph, pd.DataFrame]:
    """Erkennt Communities mit greedy modularity."""
    if G.number_of_nodes() == 0:
        return G, pd.DataFrame()

    communities = list(
        nx.algorithms.community.greedy_modularity_communities(G, weight="weight")
    )

    cluster_rows = []
    node_to_cluster = {}

    for cluster_id, community_nodes in enumerate(
        sorted(communities, key=len, reverse=True),
        start=1
    ):
        subg = G.subgraph(community_nodes)
        cluster_size = len(community_nodes)

        for node in community_nodes:
            node_to_cluster[node] = cluster_id

        cluster_rows.append({
            "cluster_id": cluster_id,
            "n_nodes": cluster_size,
            "n_edges": subg.number_of_edges(),
            "density": nx.density(subg) if cluster_size > 1 else 0.0,
        })

    nx.set_node_attributes(G, node_to_cluster, "cluster")

    cluster_df = (
        pd.DataFrame(cluster_rows)
        .sort_values("n_nodes", ascending=False)
        .reset_index(drop=True)
    )
    return G, cluster_df

def add_network_metrics(G: nx.Graph) -> nx.Graph:
    if G.number_of_nodes() == 0:
        return G

    degree_dict = dict(G.degree())
    weighted_degree_dict = dict(G.degree(weight="weight"))
    betweenness_dict = nx.betweenness_centrality(G, weight="weight", normalized=True)

    nx.set_node_attributes(G, degree_dict, "degree")
    nx.set_node_attributes(G, weighted_degree_dict, "weighted_degree")
    nx.set_node_attributes(G, betweenness_dict, "betweenness")

    return G

def export_network_nodes_with_clusters(G: nx.Graph, out_path: str = NODE_OUT) -> pd.DataFrame:
    rows = []
    for node, attrs in G.nodes(data=True):
        row = {"paper_id": node}
        row.update(attrs)
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)
    return out_df

def export_gexf(G: nx.Graph, out_path: str = GEXF_OUT) -> None:
    if G.number_of_nodes() == 0:
        return
    nx.write_gexf(G, out_path)

def plot_clustered_network(
    G: nx.Graph,
    out_path: str = PLOT_OUT,
    min_component_size: int = 3,
    figsize: tuple[int, int] = (16, 12),
    layout_seed: int = 42,
    label_top_n: int = 10
) -> None:
    if G.number_of_nodes() == 0:
        print("\nKein Netzwerk zum Plotten vorhanden.")
        return

    # Nur genügend große Komponenten anzeigen
    components = [c for c in nx.connected_components(G) if len(c) >= min_component_size]
    if not components:
        print("\nKeine zusammenhängende Komponente groß genug für Plot.")
        return

    nodes_to_keep = set().union(*components)
    H = G.subgraph(nodes_to_keep).copy()

    # Layout stärker spreizen
    n = max(len(H.nodes()), 1)
    pos = nx.spring_layout(
        H,
        weight="weight",
        seed=layout_seed,
        k=2.0 / math.sqrt(n),
        iterations=300
    )

    # Cluster-IDs
    cluster_ids = nx.get_node_attributes(H, "cluster")
    unique_clusters = sorted(set(cluster_ids.values()))

    # diskrete Farbwerte pro Cluster
    cmap = plt.cm.get_cmap("tab20", max(len(unique_clusters), 1))
    cluster_to_color = {cid: cmap(i) for i, cid in enumerate(unique_clusters)}

    node_colors = [
        cluster_to_color.get(cluster_ids.get(n, -1), (0.7, 0.7, 0.7, 1.0))
        for n in H.nodes()
    ]

    # Knotengrößen entschärfen: logarithmisch statt linear
    node_sizes = [
        NODE_SIZE_BASE + 100 * math.log1p(H.nodes[n].get("weighted_degree", 1))
        for n in H.nodes()
    ]

    # Kantenbreiten ebenfalls entschärfen
    edge_widths = [
        EDGE_WIDTH_BASE + 0.25 * math.log1p(d.get("weight", 1))
        for _, _, d in H.edges(data=True)
    ]

    plt.figure(figsize=figsize)

    nx.draw_networkx_edges(
        H,
        pos,
        alpha=0.08,
        width=edge_widths,
        edge_color="gray"
    )

    nx.draw_networkx_nodes(
        H,
        pos,
        node_color=node_colors,
        node_size=node_sizes,
        alpha=0.85,
        linewidths=0.3,
        edgecolors="black"
    )

    # Nur wichtigste Knoten labeln, und kürzer
    ranked_nodes = sorted(
        H.nodes(),
        key=lambda n: H.nodes[n].get("weighted_degree", 0),
        reverse=True
    )[:label_top_n]

    labels = {}
    for n in ranked_nodes:
        title = H.nodes[n].get("title", None)
        if pd.notna(title) and str(title).strip():
            labels[n] = str(title)[:35]
        else:
            labels[n] = str(n)

    nx.draw_networkx_labels(
        H,
        pos,
        labels=labels,
        font_size=7
    )

    plt.title(
        f"Bibliographic Coupling Network\n"
        f"(Kantengewicht >= {MIN_SHARED_REFS}, Komponenten >= {min_component_size} Knoten)"
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

def print_cluster_report(cluster_df: pd.DataFrame, G: nx.Graph) -> None:
    if cluster_df.empty:
        print("\nKeine Cluster erkannt.")
        return

    print("\n--- Cluster-Übersicht ---")
    print(cluster_df.head(15).to_string(index=False))

    print("\nNetzwerk-Statistik:")
    print("Knoten:", G.number_of_nodes())
    print("Kanten:", G.number_of_edges())
    print("Cluster:", cluster_df["cluster_id"].nunique())

# --------------------------------------------------
# Reporting / Export
# --------------------------------------------------
def print_report(
    df: pd.DataFrame,
    stats: Counter,
    inverted_index: dict[str, set[str]],
    bc_df: pd.DataFrame,
    filter_stats: Counter
) -> None:
    print("\n--- Parsing-Statistik ---")
    print("Papers gesamt:", len(df))
    print("Papers mit >=1 verwertbarer Referenz:", (df["n_ref_keys"] > 0).sum())
    print("Papers ohne verwertbare Referenz:", (df["n_ref_keys"] == 0).sum())
    print("Roh-Referenzen insgesamt:", stats["total_refs"])
    print("Per DOI erkannt:", stats["doi_refs"])
    print("Per Fallback erkannt:", stats["fallback_refs"])
    print("Verworfen:", stats["discarded_refs"])

    print("\n--- Referenzfilter ---")
    print("Eindeutige Referenz-Keys vor Filter:", filter_stats["unique_refs_before_filter"])
    print("Entfernte hochfrequente Referenzen:", filter_stats["removed_high_freq_refs"])
    print("Eindeutige Referenz-Keys nach Filter:", filter_stats["unique_refs_after_filter"])

    multi_cited_refs = sum(1 for papers in inverted_index.values() if len(papers) >= 2)
    singleton_refs = sum(1 for papers in inverted_index.values() if len(papers) == 1)

    print("\n--- Referenzverteilung ---")
    print("Singleton-Referenzen:", singleton_refs)
    print("Referenzen in >=2 Papers:", multi_cited_refs)

    if bc_df.empty:
        print("\nKeine gemeinsamen Referenzen gefunden.")
        return

    print("\nTop 10 Verbindungen:")
    print(bc_df.head(10).to_string(index=False))

    coupled_papers = pd.unique(bc_df[["source", "target"]].values.ravel()).shape[0]

    print("\nGesamtanzahl Verbindungen:", len(bc_df))
    print("Papers mit mindestens einer Kopplung:", coupled_papers)

def export_results(
    bc_df: pd.DataFrame,
    paper_ref_df: pd.DataFrame,
    nodes_df: pd.DataFrame
) -> None:
    if bc_df.empty:
        return

    bc_df.to_csv(EDGE_OUT, index=False)
    paper_ref_df.to_csv(PAPER_REF_OUT, index=False)
    nodes_df.to_csv(NODE_OUT, index=False)

    print("\nDateien exportiert:")
    print(f"- {EDGE_OUT}")
    print(f"- {PAPER_REF_OUT}")
    print(f"- {NODE_OUT}")

# --------------------------------------------------
# Main
# --------------------------------------------------
def main() -> None:
    df = load_wos_data(FILE_PATH)
    df, stats = build_reference_sets(df)

    inverted_index, filter_stats = build_inverted_index(
        df,
        max_ref_frequency=MAX_REF_FREQUENCY
    )
    paper_meta = build_paper_metadata(df)

    bc_df = build_coupling_edgelist(inverted_index, paper_meta)
    paper_ref_df = build_paper_reference_map(df)
    nodes_df = build_node_table(df)

    print_report(df, stats, inverted_index, bc_df, filter_stats)
    export_results(bc_df, paper_ref_df, nodes_df)

    if bc_df.empty:
        return

    # Netzwerk erzeugen
    G = build_network_from_edgelist(
        bc_df=bc_df,
        nodes_df=nodes_df,
        min_shared_refs=MIN_SHARED_REFS
    )

    # Cluster + Metriken
    G, cluster_df = annotate_clusters(G)
    G = add_network_metrics(G)

    print_cluster_report(cluster_df, G)

    # Knoten-Datei mit Clusterinfo überschreiben/exportieren
    export_network_nodes_with_clusters(G, NODE_OUT)

    # Gephi-Export
    export_gexf(G, GEXF_OUT)

    # Plot
    plot_clustered_network(
        G,
        out_path=PLOT_OUT,
        min_component_size=MIN_COMPONENT_SIZE,
        figsize=FIGSIZE,
        layout_seed=LAYOUT_SEED,
        label_top_n=LABEL_TOP_N
    )

    print("\nZusätzliche Netzwerkdateien exportiert:")
    print(f"- {GEXF_OUT}")
    print(f"- {PLOT_OUT}")

if __name__ == "__main__":
    main()