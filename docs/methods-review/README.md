# Methods review: protocol and ledger

This folder records the methods review that takes litsynth from the project-study code
(tag `v0.2-pre-review`) to a published v1.0. Every method step, from corpus curation to
Q&A, must be shown to be purposeful, the best of a pre-registered set of candidates,
validated, and fully tested. The goal is a tool paper and then a methods paper, possibly
with a domain expert and a second rater.

**Every session reads this file and its stage file first.** The ledger, not a chat
transcript, carries the state from one session to the next.

| Path | Holds |
|---|---|
| `README.md` | This protocol (decision rules, statistics, validation kit, stage order, playbook) |
| `inventory/` | The cold-read inventories and the programme critique of 2026-12-10, verbatim |
| `stages/Sx.md` | Per stage: findings, method cards in scope, pre-registration, evidence, decisions, review, sign-off |
| `literature/README.md` | Literature list with status; `literature/notes/<ID>.md` holds one reading note per paper |
| `REFERENCES.md` | Verified citations only; nothing is cited from memory |
| `baseline/` | The state before the review: test and lint results, golden hashes of the reported runs |
| `../methods/register.yaml` | Machine-readable register of every method step (read by runs and by agents) |
| `../methods/<id>.md` | One method card per register entry |

## Decisions already taken (2026-12-10)

1. The tool comes first, then a paper. The review is held to the methods-paper bar.
2. **One full pass.** Each stage is taken to full depth (correctness and best-option
   comparison) before the next starts. The tool is released at the end (S12).
3. Better methods may change results, and new defaults get new run ids. The project-study
   runs `65fb1dd7b268` (flow) and `f8c3cb7fbe18` (wilden) stay reproducible from tag
   `project-study-final`.
4. The bibliometric half (Tobias Wolf's) gets a full review, and changes are allowed.
   Tobias is informed at the start of S9.
5. Validation uses artificial designs (V1–V12 below), with a domain expert as the flow
   domain expert. A colleague act as second rater. Wilden (2018) is the
   reproduction reference.

## Decision protocol (every method step)

Each method step, analytic figures included, gets a **method card** (`docs/methods/<id>.md`)
and an entry in `docs/methods/register.yaml`.

1. **Purpose.** Which question of a literature reviewer it answers, and what breaks if it
   is removed.
2. **Current state.** file:line, and every parameter with its source: config key,
   hard-coded literal, or library default.
3. **Candidate set.** Canonical work plus 2024–26 literature, and always "remove it". The
   claim is "best among this pre-registered set", never "best available".
4. **Pre-registration**, written into `stages/Sx.md` and **committed on its own before
   anything runs**, so the git history proves the order. It fixes:
   - one primary endpoint;
   - guardrail criteria, each with a non-inferiority margin;
   - the smallest effect size of interest (SESOI); equivalence claims use TOST;
   - the Holm family (the primary-endpoint comparisons within that decision);
   - the tie rule: the simpler option, or the current default, wins;
   - the transparency rubric;
   - the compute budget.
5. **Evidence.** Literature notes and experiments. Every number traces to a manifest in
   `data/experiments/<id>/`.
6. **Decision.** Keep, change the default, expose as an option, or remove, with the rule
   that decided it. Result-changing decisions go to the user for sign-off.
7. **Tests in four tiers:**
   1. correctness on hand-computable cases;
   2. invariants (property-based);
   3. recovery of known structure on synthetic data;
   4. regression against golden outputs, with numeric tolerances across macOS and Linux.
8. **Documentation.** Each config comment states the value, the reason and the evidence
   file. Each citation is verified and logged in `REFERENCES.md`.

**Defect policy.** A fix that leaves results at the reported settings unchanged goes in
at once, with a regression test, and is logged under "Defect fixes" in the stage file.
Fixes that change results are decided in their stage, through the protocol above.

## Statistical conventions

- **Two phases.** Screen with 10 seeds on subsamples; confirm the top 3 with 30 seeds.
- **Resampling** is subsampling without replacement. Never bootstrap texts: duplicates
  inflate co-occurrence counts and phrase detection.
- **Topic comparisons** are K-matched or report K. No single weighted composite score.
- **Across-dataset tests** (Demšar 2006; Benavoli et al. 2017) use the ≥ 20 V1
  semi-synthetic corpora as the datasets.
- **Outliers.** BERTopic's −1 counts as its own class in every AMI and ARI, and coverage
  is reported separately.
- **Multiverse.** Run a random sample of specifications, not the full grid.
- **Never tune and evaluate on the same metric and data.** Never compare c_v across
  different K without K matching.

## Validation toolbox (built in S3, used by every later stage)

| ID | Design | Validates |
|---|---|---|
| V1 | Semi-synthetic corpora on a difficulty ladder: (a) across subfields, (b) topics within one subfield, (c) planted vocabulary themes injected into real abstracts at controlled doses. Size, imbalance (one topic ≈ 35%), overlap and noise vary. Labels come from outside the text (venue, citations, injection). Scored at several granularities. | topic and community recovery, K estimation |
| V2 | Planted networks: LFR graphs, planted concept graphs | Leiden settings, consensus, thresholds |
| V3 | Null models: word-shuffled documents, configuration-model graphs, year-permuted corpora | modularity, trend and drift above chance |
| V4 | Metamorphic tests: document-order permutation, injected duplicates, UK/US spelling, truncated abstracts, focal term removed | invariances |
| V5 | Injected signals: a theme growing over the years; synthetic semantic change (Shoemark et al. 2019) | connectivity tables, dynamic topics, drift |
| V6 | Curation noise: OCR and typo variants of the focal surname (recall); every reference surname token (false positives); perturbed duplicate titles | citation check, duplicate detection |
| V7 | Round-trip of reference strings: render known records in Scopus and OpenAlex form, then parse them | reference parsing and keys |
| V8 | Differential tests against bibliometrix, VOSviewer and Pajek-style SPLC on textbook graphs; hand-computed NPMI fixtures | coupling, normalisation, coherence, main path |
| V9 | Wilden's A3 clusters, A5 trends and keyword figures, with a permutation null and a bootstrap CI on AMI. **Reproduction evidence, not validation.** A3 holds coupling clusters, so text-vs-A3 agreement measures how far text and citation structure diverge. | reproduction |
| V10 | LLM judge: word intrusion, topic–label fit, paper–topic fit. ≥ 100 topics, one display form for all methods. The domain expert plus a second rater on ≥ 50% of items. The judge comes from a different model family than any LLM topic model, with an open-weight replica. α ≥ 0.667 is pre-registered; below it, the judge is dropped as a criterion. | topic quality, Track D |
| V11 | Pseudo-queries (an LLM writes a question answered by one known abstract), plus the domain expert's real questions with relevance marks | retrieval, citation faithfulness |
| V12 | Mutation testing (mutmut) of the pure-math functions | that the tests catch wrong math |

**External reference corpus for coherence:** a versioned OpenAlex field dump of ≥ 50k
abstracts.

**Sealed confirmation corpus:** built in S1 from OpenAlex (a different field and focal
work, defined by a keyword query). Its hash is logged and it is **opened only in S12**.
Headline claims rest on it plus V1, because flow, wilden and flow-open are all in-sample.

## Stage order

| # | Stage | Sessions | People |
|---|---|---|---|
| S0 | Setup, environment, baseline, ledger, licence, literature intake | 1–2 | Tobias (licence) |
| S1 | Data: retrieval, curation, ingestion, OpenAlex, sealed corpus | 3 | The domain expert: borderline sample |
| S2a | Preprocessing: defects, parse cache, harness | 1 | — |
| S3 | Yardstick, statistics, validation kit V1–V7, LLM judge | 3–4 | The domain expert + 2nd rater: calibration |
| S2b | Preprocessing decisions (multiverse, judged with S3) | 1–2 | — |
| S4 | Track A: co-occurrence | 2–3 | — |
| S5 | Track C: NMF / LDA / LSA | 1–2 | — |
| S6 | Track B: BERTopic and alternatives | 3 | — |
| S9 | Bibliometrics (before S7, which needs its clusters) | 3–4 | Tobias informed |
| S7 | Cross-method synthesis, external evidence, replication and analysis scripts | 1–2 | The domain expert + 2nd rater: blind topic review |
| S8 | Temporal and diachronic | 2 | The domain expert: drift plausibility |
| S10 | LLM layer (Track D, labels, narratives) | 1–2 | The domain expert: coding sample |
| S11 | RAG / Q&A | 1–2 | The domain expert: query set |
| S12 | Joint robustness, v1.0 runs, sealed corpus, docs, release, paper outline | 3 | — |

## Session playbook

| Setting | Recommendation |
|---|---|
| Scope | One stage, or one part of a multi-session stage. Always a new session. |
| Model | Opus for the main thread; fast mode off. |
| Effort | high by default; xhigh for S3, S4, S6, S8, S9. |
| Start | Plan mode with the kickoff prompt below. The pre-registration gets its own commit before anything runs. |
| After approval | Accept edits on branch `methods-review`. Long runs go to the background. Claude never pushes. |
| Literature | One Sonnet agent per paper, using the note template in `literature/README.md`, in waves of ≤ 8. For more papers, ask for a workflow. |
| Code agents | ≤ 2 Explore agents, only for wide scopes. Small lookups inline. |
| Review agent | At stage end, one fresh Opus agent gets the code and outputs (not the conclusions) and tries to break each decision. Answers go under "Adversarial review". |
| End of session | Ledger, register and cards updated; `pytest -q` and `ruff check src tests scripts` green; a commit; result-changing decisions listed for sign-off. |

**Kickoff prompt** (replace Sx):

> Methods review, stage Sx. Read docs/methods-review/README.md, stages/Sx.md, the Sx part
> of inventory/ and the literature notes it lists. Read the code of every method in scope
> in full. Then, in plan mode: (1) draft the method cards (purpose, current state,
> candidate set); (2) pre-register the experiments: primary endpoint, guardrails and
> margins, SESOI, Holm family, tie rule, transparency rubric, compute budget; (3) list any
> literature still missing as one full list and stop until I confirm the PDFs are in
> docs/reference/methods/. No claim without file:line or a verified source.

## Gate at the end of every stage

- Every in-scope `register.yaml` entry has a decision, a complete card, tests in each
  applicable tier, and verified citations.
- The pre-registration commit is older than the experiment commits.
- `pytest -q` and `ruff check src tests scripts` pass.
- Every result change has a before/after report.
- The review agent's objections are answered in the stage file.
- The user has signed off.

## Release criteria (S12)

- V12 kills ≥ 80% of mutants in the pure-math functions.
- CI passes on GitHub.
- The v1.0 runs reproduce from a clean clone (flow-open and the sealed corpus from open
  data; flow and wilden with the Scopus exports), and their run ids are pinned in tests.
- The judge's and the raters' α are reported.
- No stale config comment remains.
- An agent can answer "which methods, which settings, how stable" from a run's
  `methods_manifest.json` alone.
