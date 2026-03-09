import re
import math
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt


# --------------------------------------------------
# configurations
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
# network parameter
# --------------------------------------------------
MIN_SHARED_REFS = 5            # higher threshhold for min amount of shared references (treat carefully!)
MIN_COMPONENT_SIZE = 5         # only show components larger than this size in the plot
MAX_REF_FREQUENCY = 10         # reduce high frequeny among the shared references (treat carefully!)
FIGSIZE = (16, 12)
LAYOUT_SEED = 42
LABEL_TOP_N = 10               # less labels for better visability
EDGE_WIDTH_BASE = 0.2
NODE_SIZE_BASE = 40


# --------------------------------------------------
# Normalization 
# --------------------------------------------------
def normalize_text(text: str) -> str:
    '''small letters, delete accentuation and spaces'''
    if text is None:
        return ""
    text = str(text)
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def normalize_author(author: str) -> str:
    """
    normalize author to "Last Name | (First Letter First Name)":
    "AHMED S", "Ahmed Sara", "Ahmed S." -> "ahmed|s"
    """

    author = normalize_text(author)
    author = author.replace(".", "")
    author = re.sub(r"[^a-z0-9\s\-\[\]]", "", author).strip()

    if author.startswith("[") and author.endswith("]"):
        author = author[1:-1].strip()

    if not author:
        return ""

    parts = author.split()
    surname = parts[0]
    initials = "".join(p[0] for p in parts[1:] if p)

    key = f"{surname}|{initials}".strip("|")
    if key.startswith("anonymous") or key.startswith("anon"):
        return ""
    return key
