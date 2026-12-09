# Study: the literature citing Csikszentmihalyi (1975)

**Focal work.** Csikszentmihalyi, M. (1975). Play and intrinsic rewards.
*Journal of Humanistic Psychology*, 15(3), 41–63. The article introduces
**flow**, the experience of complete absorption in an activity that is rewarding
in itself (autotelic) and arises when perceived challenge and skill are in
balance.

**Aim.** Map how research in leading business and marketing journals has
taken up flow theory: which research streams exist, how they relate, and how
they have changed over time. The study applies the procedure of Wilden et al.
(2018) to this focal work and extends it with neural topic models.

**Dataset name:** `flow` · **Final run:** `65fb1dd7b268`

## Corpus

Source: a Scopus search for documents that reference Csikszentmihalyi,
exported on 13 May 2026 (7,331 records). Curation version 4
(`config/curation/flow.yaml`, `scripts/curation/curate_csikszentmihalyi.py`):

| Step | Rule | Papers left |
|---|---|---|
| Export | | 7,331 |
| Citation check | A reference names Csikszentmihalyi: surname within edit distance 4 (Scopus spells it in many ways), or the abbreviated form "Mihaly C.", or a reference that starts with one of his titles without an author | 7,279 |
| Journal quality | The journal is in FT50 ∪ ABS ≥ 3 ∪ VHB Marketing ≥ B ∪ Scopus Q1 Marketing (155 journals) | 1,951 (both checks) |
| Abstract | The abstract is not a publisher placeholder; 16 placeholders were replaced by hand with text written by the authors or the journal, 12 papers removed | 1,939 |
| Duplicates | Exact and near-duplicate records (same work exported twice) removed | **1,925** |

The corpus is sorted by citation count (most cited first), and `paper_id` is the
row number. The allow-list keeps the FT50 list exactly as supplied by the
supervisor. Every dropped paper and its reason are listed in
`data/curation/flow/dropped_papers_v4.csv`.

## Configuration

| What | Where |
|---|---|
| Study settings (paths, preprocessing, seed) | `config/flow.yaml` |
| Stop lists (general, keep-list, concept list) | `config/stopwords/flow/` |
| Model settings of the three tracks | `config/models/flow/` |
| Temporal windows | `config/temporal.yaml` (dynamic BERTopic: ten windows, 1984–1990 then four-year windows to 2026, with a boundary at 2010/2011), `config/diachronic.yaml` (drift: 1984–2010, 2011–2018, 2019–2026) |
| Bibliometrics (periods 1975–2010, 2011–2026 and the full span) | `config/bibliometrics/flow.yaml` |

BERTopic uses `n_neighbors = 30` and `min_cluster_size = 20`, chosen by a
seed-aware grid search (`scripts/tuning/tune_bertopic_seedaware.py`) and
confirmed over 10 seeds. The temporal windows nest in the bibliometric
periods, so the text and the citation results can be read side by side.

## Results (run `65fb1dd7b268`)

| Track | Result |
|---|---|
| Co-occurrence | 5 communities of concepts (Leiden, medoid of 21 seeds) |
| NMF | 7 topics |
| BERTopic | 15 topics |

*Flow* is among the top words of all three tracks, and *flow experience*,
*enjoyment*, *immersion* and *intrinsic motivation* are concepts of the
co-occurrence network: a check that preprocessing keeps the vocabulary of the
focal work. Directory contents:
[../outputs.md](../outputs.md).

```bash
litsynth run flow && litsynth temporal flow && litsynth diachronic flow && litsynth index flow
litsynth bibliometrics flow
```
