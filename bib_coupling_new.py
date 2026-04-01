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
# Normalization 
# --------------------------------------------------

def normalize_text(text: str) -> str:
    if not text:
        return ""
    # Unicode-Normalization -> delete accentuation e.g. é, ö, á
    # only lower case

    text = unicodedata.normalize("NFD", str(text))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.lower()

    # keep only letters, numbers, spaces and -
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    # collabs multiple spaces
    return re.sub(r"\s+", " ", text).strip()


def normalize_author(author: str) -> str:
    author = normalize_text(author)
    parts = author.split()
    
    # "et al" und Suffixe filtern
    parts = [p for p in parts if p not in ("et", "al", "jr", "sr", "ii", "iii")]
    
    # Abbruch bei Anonymous oder leeren Daten
    if not parts or parts[0] in ("anonymous", "anon"):
        return ""

    # Der erste Teil ist der Nachname
    surname = parts[0]
    # Alle weiteren Teile liefern die Initialen
    initials = "".join(p[0] for p in parts[1:])
    
    # Rückgabe im Format nachname|initialen
    return f"{surname}|{initials}".strip("|")
