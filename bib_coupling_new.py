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

