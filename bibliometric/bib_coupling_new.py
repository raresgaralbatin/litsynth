import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations

import pandas as pd


# 
# Configuration
# 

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


# 
# Constants
# 

SURNAME_PREFIXES = {
    "von", "van", "der", "den", "de", "del", "della", "di", "da",
    "dos", "das", "du", "la", "le", "el", "al", "bin", "ibn"
}

AUTHOR_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


#
# Normalization
#

def normalize_text(text: str) -> str:
    # lowercase, accents, spaces

    if pd.isna(text):
        return ""
    text = str(text)
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_author(author: str) -> str:
    """
    heuristic normalization for authors
    as fallback to DOI -> rather conservative

    'AHMED S'      -> 'ahmed|s'
    'Ahmed Sara'   -> 'ahmed|s'
    'Ahmed S.'     -> 'ahmed|s'
    """
    author = normalize_text(author)
    if not author:
        return ""

    author = re.sub(r"[(){}]", " ", author)
    author = author.replace(".", " ")

    # delete et al 
    author = re.sub(r"\bet\s+al\b", " ", author, flags=re.I)

    # keep simple characters
    author = re.sub(r"[^a-z0-9\s\-\[\]]", " ", author)
    author = re.sub(r"\s+", " ", author).strip()

    # [Anonymous] -> anonymous
    if author.startswith("[") and author.endswith("]"):
        author = author[1:-1].strip()

    if not author:
        return ""

    parts = author.split()
    if not parts:
        return ""

    # delete suffixes at the end
    while parts and parts[-1] in AUTHOR_SUFFIXES:
        parts.pop()

    if not parts:
        return ""

    # delete anonymous entries
    if len(parts) == 1 and parts[0].startswith(("anonymous", "anon")):
        return ""

    
    # conservative name-logic:
    # if prefix -> take prefix + next token

    if parts[0] in SURNAME_PREFIXES and len(parts) >= 2:
        surname_parts = [parts[0], parts[1]]
        idx = 2
    else:
        surname_parts = [parts[0]]
        idx = 1

    surname = "-".join(surname_parts)

    given_parts = parts[idx:]
    initials = "".join(p[0] for p in given_parts if p)

    key = f"{surname}|{initials}".strip("|")
    if key.startswith(("anonymous", "anon")):
        return ""

    return key


def normalize_source(text: str) -> str:
    """
    Clean Title for Fallback Matching
    cut off everything after "doi"
    """

    text = normalize_text(text)
    if not text:
        return ""

    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\bdoi\b.*$", "", text) 
    text = re.sub(r"[^a-z0-9\s\-&:/]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

