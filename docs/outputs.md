# Outputs

Everything a run produces is in `data/outputs/<run_id>/`. Files marked
*(script)* are added by an analysis script after the pipeline; all others are
written by `litsynth run`, `temporal`, `diachronic` and `index`.

```
<run_id>/
├── run_summary.json              dataset, configuration, seed, spaCy model, paper counts, vocabulary size, run time
├── <corpus>_with_ids.csv         the corpus with its paper_id column (paper_id = row of the curated CSV)
├── papers_index.csv              paper_id, uid, title, year, authors, doi
├── all_methods_papers.{csv,xlsx} one row per paper, the assignment of every method side by side
├── method_agreement.{csv,md}     AMI / ARI between every pair of methods (script)
├── cooccurrence/                 Track A
├── classical/                    Track C
├── bertopic/                     Track B
├── bertopic_stability/           BERTopic seed sweep (script)
├── temporal/                     year-sliced analysis
├── diachronic/                   concept drift
└── wilden_comparison/            comparison with the published study, wilden only (script)
```

Topic and community ids are local to each method: `nmf_topic_id = 3` and
`bertopic_topic_id = 3` are unrelated. Read the label columns.

## Track A: co-occurrence (`cooccurrence/`)

The concept network, an open alternative to Leximancer's concept maps: concepts are nouns and noun
phrases, edges are PPMI-weighted co-occurrences in a ±5-token window, and
communities are found by Leiden (the medoid partition over seeds).

| File | Content |
|---|---|
| `concept_network.html` | Interactive network (pyvis): nodes are concepts, colours are communities. Open in a browser. |
| `concept_network.{gexf,json}` | The same network for Gephi or other tools. |
| `community_membership.csv` | concept → community of the reported partition. |
| `community_summary.json` | Per community: name, size, top concepts, mean PMI, share of documents covered, cohesion (mean cosine of the members' PPMI vectors) and nearest community. |
| `community_table.{csv,md,html}` | Communities with their top concepts, in the layout of the report tables. |
| `concept_neighbours.csv` | The ten most similar concepts of each concept by cosine of PPMI vectors (concepts used in similar contexts, whether or not they co-occur). |
| `connectivity_table.parquet` | Years × communities: share of each year's papers that mention at least one concept of the community. The analogue of Wilden et al., Appendix A5. |
| `connectivity_table_normalised.{csv,md}` | The same table in the form of Appendix A5: each year's row divided by its maximum, so the most-connected community of a year is 100% (script: `scripts/analysis/connectivity_normalise.py`). |
| `leiden_comparison.json` | Agreement (ARI) between the reported Leiden partition and Louvain. |
| `stability_summary.json` | Community count and modularity over the seeds, the selected (medoid) seed, and agreement (ARI) between the partitions. |
| `papers.csv` | Each paper's primary community: the community that holds most of its concepts. Track A clusters concepts, not papers, so this is a derived assignment; `n_concepts_in_primary / total_concepts_matched` shows how clear it is. |

## Track C: classical topic models (`classical/`)

| File | Content |
|---|---|
| `coherence_grid.html`, `coherence_grid_{nmf,lda,lsa}.csv` | Coherence (c_v) against the number of topics; K is chosen on this grid. |
| `{nmf,lda,lsa}_topic_words.json` | Label and top words per topic. |
| `{nmf,lda,lsa}_doc_topics.parquet` | Topic weights per paper. |
| `{nmf,lda,lsa}_papers.csv` | Each paper's dominant topic and its weight. |
| `{nmf,lda,lsa}_wordclouds.png` | Word clouds per topic. |
| `tfidf_matrix.npz`, `tfidf_feature_names.json`, `count_matrix.npz` | The document-term matrices (NMF and LSA use TF-IDF, LDA uses counts). |

NMF is the production model; LDA and LSA are fitted for comparison
(`litsynth run --research-classical`).

## Track B: BERTopic (`bertopic/`)

| File | Content |
|---|---|
| `topic_info.csv`, `topic_keywords.json` | Per topic: size, label, top words, representative documents. Topic `-1` holds the outliers left after reassignment. |
| `doc_topics.parquet`, `papers.csv` | Each paper's topic, probability and outlier flag. |
| `embeddings.npy`, `embeddings.meta.json` | The SPECTER embeddings of this run, with a fingerprint of the corpus and the text they were computed from. Re-used by later stages and by the Q&A. |
| `embeddings_2d.npy` | 2-D UMAP projection for the scatter plot. |
| `bertopic_model/` | The fitted model in BERTopic's safetensors format. |
| `topic_barchart.html`, `topic_heatmap.html`, `intertopic_distance.html`, `topic_scatter.html`, `topic_wordclouds.png` | Visualisations. |
| `run_metadata.json` | Configuration of the fit, number of documents and topics, timestamp. |

`bertopic_stability/` *(script: `scripts/robustness/bertopic_stability_sweep.py`)*
refits BERTopic over several seeds on the same embeddings and reports the
number of topics per seed and the pairwise agreement (AMI) of the partitions.

## Temporal analysis (`temporal/`, `diachronic/`)

| File | Content |
|---|---|
| `temporal/dynamic_bertopic/topics_over_time.{csv,parquet}` | Dynamic BERTopic: topic representations and frequencies per time window. |
| `temporal/viz/*.html` | Trend charts per track, the theme stream graph and the dynamic-topic chart. |
| `temporal/temporal_run_metadata.json` | Windows and parameters used. |
| `diachronic/drift_summary.csv` | Per central term and window: number of papers, document frequency, and the cosine of its PPMI vector to the first window and to the previous one (lower = more drift). |
| `diachronic/neighbors_by_year.csv` | The nearest neighbours of each central term in each window. |
| `diachronic/viz/neighbors_constellation_<term>.html` | The neighbourhood of a term across windows. |

## Outside the run directories

| Folder | Content |
|---|---|
| `data/processed/` | Cached `Paper` records (`papers_<run_id>.parquet`), tokenised corpus (`tokenized_<run_id>.json`) and run metadata, shared by all stages and the Q&A. |
| `data/curation/<study>/` | Curation funnel, dropped papers with reasons, journal allow-list, source comparisons. |
| `data/benchmark/` | Embedding, method and tokeniser benchmarks (`scripts/benchmarks/`). |
| `data/tuning/` | Hyperparameter grids (`scripts/tuning/`). |
| `data/outputs/bibliometrics/<dataset>_<id>/` | Output of `litsynth bibliometrics`: per period, coupling and co-citation clusters, themes, main paths, figures. `<id>` is a 12-character digest of the corpus file, the source-format YAML and the validated bibliometric configuration (`bibliometric_run_id`), so a changed setting gets a new directory. |
