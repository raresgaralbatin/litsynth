# Study: replication of Wilden et al. (2018)

**Reference study.** Wilden, R., Hohberger, J., Devinney, T. M., & Lavie, D.
(2018). *Revisiting James March (1991): Whither exploration and
exploitation?* SSRN working paper 3266456. It maps the 3,949 articles citing
March (1991) up to 2016 with bibliographic coupling (BibExcel, Gephi) and
text mining (Leximancer).

**Focal work.** March, J. G. (1991). Exploration and exploitation in
organizational learning. *Organization Science*, 2(1), 71–87.

**Aim.** Run the open pipeline on the reference study's own subject, to compare
its output with the published one. This is the validation case for the
transparent replacement of Leximancer (Track A), and the corpus on which the
neural tracks are compared against it.

**Dataset name:** `wilden` · **Final run:** `f8c3cb7fbe18`

## Corpus

Source: Scopus, the citing list of the March (1991) record, document type
Article, 1991–2016. Curation (`config/curation/wilden.yaml`,
`scripts/curation/curate_wilden.py`):

| Step | Papers left |
|---|---|
| Export | 4,840 |
| Abstract present (not a publisher placeholder) | 4,722 |
| Duplicates removed | **4,709** |

No journal filter: the reference study used none. Three exports were compared
before Scopus was chosen (`scripts/replication/wilden_source_decision.py` →
`data/curation/wilden/wilden_source_decision.md`): the Web of Science
spreadsheet export has no reference lists, so no coupling is possible from it.
Of the 102 publications in the reference study's Appendix A3, 77 are in the
Scopus corpus (72 of them among its 500 most-cited articles, the coupling
input); 14 of the 25 missing ones are typed Review in Web of Science, a type
the Article filter excludes (`scripts/replication/compare_wilden_to_published.py`
→ `data/curation/wilden/wilden_vs_published.md`).

## Configuration

| What | Where |
|---|---|
| Study settings | `config/wilden.yaml` |
| Stop lists, derived from this corpus by the same procedure as for `flow` | `config/stopwords/wilden/` |
| Model settings | `config/models/wilden/` |
| Temporal windows | `config/temporal.yaml` and `config/diachronic.yaml` (`wilden` entries: 1991–2000, 2001–2010, 2011–2016) |

BERTopic uses `n_neighbors = 30` and `min_cluster_size = 30`, chosen by the
same seed-aware grid search as for `flow`.

The bibliometric half has no configuration for this study yet; adding
`config/bibliometrics/wilden.yaml` with the reference study's periods would
enable `litsynth bibliometrics wilden`.

## Results (run `f8c3cb7fbe18`)

| Track | Result |
|---|---|
| Co-occurrence | 6 communities of concepts |
| NMF | 13 topics |
| BERTopic | 29 topics |

The comparison with the published themes and connectivity table is produced by
`scripts/replication/compare_wilden_text.py` (into `<run>/wilden_comparison/`);
the keyword-frequency figures of the reference study (exploration,
exploitation, ambidexterity over time) by
`scripts/replication/wilden_keyword_frequencies.py`.
