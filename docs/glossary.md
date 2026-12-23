# Glossary

The project spans topic modelling, bibliometrics, management research and
psychology. This page fixes the sense in which a term is used here.

## Topic models

| Term | Meaning here |
|---|---|
| **Topic** | Method-local. BERTopic: a cluster of documents found by HDBSCAN, described by c-TF-IDF. LDA: a probability distribution over words. NMF and LSA: a component of the matrix factorisation. Co-occurrence: a community of *concepts*, not of documents. |
| **K** | Number of topics. Chosen by the data in BERTopic (density of the embedding space), by a coherence grid in NMF, LDA and LSA. |
| **c_v** | Topic coherence after Röder, Both & Hinneburg (2015): how strongly a topic's top words co-occur in the corpus, from NPMI and cosine similarity over a sliding window. The main quality score; `c_npmi` and `u_mass` are computed alongside (`evaluation/coherence.py`). |
| **Topic diversity** | How distinct the topics are: share of unique words among all topics' top words, and pairwise Jaccard distance (`evaluation/diversity.py`). |
| **Outlier** | A document HDBSCAN assigns to no cluster (topic `-1`). BERTopic's `reduce_outliers` reassigns most of them to the nearest topic. |
| **c-TF-IDF** | BERTopic's word scoring: each topic's documents are joined into one document, and words are ranked by TF-IDF across these topic documents. |
| **SPECTER** | `allenai-specter`, a sentence encoder trained on citation links between scientific papers; the production embedding of BERTopic and the Q&A. |
| **UMAP** | Dimensionality reduction before clustering (`n_neighbors`, abbreviated *nn*, sets how local the structure is). |
| **HDBSCAN** | Density-based clustering that chooses the number of clusters itself (`min_cluster_size`, *mc*; `min_samples`, *ms*). |
| **NMF / LDA / LSA** | Non-negative matrix factorisation (TF-IDF input, deterministic initialisation; the production classical model), latent Dirichlet allocation (word counts, probabilistic) and latent semantic analysis (truncated SVD of TF-IDF). |
| **Seed-aware tuning** | Choosing hyperparameters on their behaviour over several seeds (spread of K, agreement between partitions, collapsed fits), not on one lucky seed (`scripts/tuning/tune_bertopic_seedaware.py`). |

## Co-occurrence track (an open alternative to Leximancer's concept maps)

| Term | Meaning here |
|---|---|
| **Concept** | A noun or noun phrase that passes the frequency floors and the stop lists. |
| **PMI / PPMI** | Pointwise mutual information, `log P(a,b) / (P(a) P(b))`: how much more often two concepts co-occur than by chance. PPMI keeps only positive values; the network's edge weights are PPMI. |
| **First- and second-order similarity** | First order: two concepts co-occur (an edge). Second order: they have similar PPMI profiles, i.e. they occur in similar contexts, whether or not together (`concept_neighbours.csv`). |
| **Louvain / Leiden** | Community detection by modularity. Leiden guarantees connected communities and is the reported algorithm; Louvain is computed for comparison. |
| **Medoid partition** | The Leiden partition, among those of several seeds, that agrees most with all the others. It removes the arbitrariness of reporting one seed. |
| **Modularity** | How much denser the edges within communities are than expected by chance. |
| **Connectivity table** | Years × communities: the share of a year's papers that mention a community's concepts. The analogue of Wilden et al. (2018), Appendix A5. |

## Agreement and stability

| Term | Meaning here |
|---|---|
| **ARI** | Adjusted Rand index: agreement of two partitions, corrected for chance (1 identical, 0 chance level). |
| **AMI** | Adjusted mutual information: the same, information-theoretic; suited to partitions with different numbers of clusters. |
| **Paired Wilcoxon test** | Non-parametric test of whether one method scores systematically higher than another over the same seeds (used in the benchmarks). |

## Bibliometrics

| Term | Meaning here |
|---|---|
| **Bibliographic coupling** | Two citing papers are coupled when they share references; the strength is the number of shared references. Groups papers by the literature they build on. |
| **Co-citation** | Two references are co-cited when a paper cites both; groups the cited works. |
| **Salton cosine** | Normalised coupling or co-citation strength: the shared count divided by the geometric mean of the two items' totals (references for coupling, citing papers for co-citation). |
| **Main path / SPLC** | The search-path link count of a citation link is the number of citation paths through it that start at any paper and end at a sink (a paper not cited within the corpus). The main path follows the links with the highest counts and traces the field's backbone. |

## The studies

| Term | Meaning here |
|---|---|
| **Wilden et al. (2018)** | The reference study: bibliographic coupling and Leximancer text mining of the papers citing March (1991). Replicated by the `wilden` study. |
| **March (1991)** | *Exploration and exploitation in organizational learning*: exploration (search, variation, experimentation) against exploitation (refinement, efficiency, execution). |
| **Leximancer** | The proprietary text-mining tool of the reference study; the co-occurrence track is an open, documented alternative to its concept maps. |
| **Csikszentmihalyi (1975)** | *Play and intrinsic rewards*, the focal work of the `flow` study. |
| **Flow** | The experience of complete absorption in an activity, which arises when challenge and skill are in balance; **autotelic**: rewarding in itself. |
| **Journal allow-list** | FT50 ∪ ABS ≥ 3 ∪ VHB Marketing ≥ B ∪ Scopus Q1 Marketing: the journals the `flow` corpus is restricted to. |

## The code

| Term | Meaning here |
|---|---|
| **Paper** | The canonical record (`ingestion/base.py`); every source adapter produces it, every analysis reads it. |
| **ProcessedCorpus** | The tokenised corpus shared by all tracks. |
| **uid** | A paper's identity across runs: the DOI if present, else a source-specific id. |
| **paper_id** | A paper's row in the curated corpus (1 = most cited); stable within one corpus version. |
| **run id** | The 12-character digest of a run's inputs, and the name of its output directory ([architecture.md](architecture.md#run-identity)). |
| **Track A–D** | A co-occurrence, B BERTopic, C classical topic models, D LLM extraction. |
| **RAG** | Retrieval-augmented generation: the Q&A retrieves papers (BM25 and SPECTER, fused by reciprocal-rank fusion, reranked by a cross-encoder) and answers from their abstracts with citations. |
