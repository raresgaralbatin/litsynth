# Methods review: protocol and ledger

This folder records the methods review that takes litsynth from the project-study code
(tag `v0.2-pre-review`) to a published v1.0. Every method step, from corpus curation to
Q&A, must be shown to be purposeful, the best of all candidates that could be found and run,
validated, and fully tested. The goal is a tool paper and then a methods paper, possibly
with domain experts as co-authors. Since the strategy review of 2026-12-10
(`strategy/`), the review also builds what makes the tool worth using: uncertainty,
provenance and reports as outputs, an open-data path, and interfaces for agents.

**Every session reads this file and its stage file first.** The ledger, not a chat
transcript, carries the state from one session to the next.

| Path | Holds |
|---|---|
| `README.md` | This protocol (decision rules, statistics, validation kit, stage order, playbook) |
| `inventory/` | The cold-read inventories and the programme critique of 2026-12-10, verbatim |
| `strategy/` | Strategy review of 2026-12-10: decision memo (`README.md`), report, seven research notes |
| `stages/Sx.md` | Per stage: findings, method cards in scope, pre-registration, evidence, decisions, review, sign-off |
| `literature/README.md` | Literature list with status; `literature/notes/<ID>.md` holds one reading note per paper |
| `REFERENCES.md` | Verified citations only; nothing is cited from memory |
| `baseline/` | The state before the review: test and lint results, golden hashes of the reported runs |
| `../methods/register.yaml` | Machine-readable register of every method step (read by runs and by agents) |
| `../methods/<id>.md` | One method card per register entry |

## Decisions already taken (2026-12-10)

1. The tool comes first, then a paper. The review is held to the methods-paper bar.
2. **One full pass, with a way back.** Each stage is taken to full depth (correctness and
   best-option comparison) before the next starts. A later finding can reopen it ("Going back"
   below, added 2026-12-24). The tool is released at the end (S12b); public pre-releases come earlier (SR).
3. Better methods may change results, and new defaults get new run ids. The project-study
   runs `65fb1dd7b268` (flow) and `f8c3cb7fbe18` (wilden) stay reproducible from tag
   `project-study-final`.
4. The bibliometric half (Tobias Wolf's) gets a full review, and changes are allowed.
   Tobias is informed at the start of S9.
5. Validation uses artificial designs (V1–V12 below), with a flow
   domain expert. A colleague acts as second rater. Wilden (2018) is the
   reproduction reference.
6. Licence: MIT, agreed with Tobias. leidenalg and python-igraph are GPL
   dependencies, imported, not bundled.
7. Scope (session 2): the review also makes the tool valuable to researchers in many
   fields and to AI agents, "bigger than bibliometrix and Leximancer, but transparent and
   configurable". The resulting changes are in `strategy/README.md`; the user signed off its
   decisions D1–D7 and the revised stage order on 2026-12-23.
8. People: collaborators are approached when the user decides. Stages that need them
   wait for that decision.

## Product goals for v1.0 (D1, signed off 2026-12-23)

v1.0 is **validated** (the protocol below), **auditable** (every headline number has an
interval, every map element links to its papers), **open-reproducible** (frozen OpenAlex
inputs anyone can re-run; licensed corpora are verified, not shared), and
**agent-readable** (JSON CLI, read-only MCP, `methods_manifest.json`). The six
capabilities and the stages that build them are in `strategy/README.md`.

**Output rule.** New output types (stability, provenance, reports) appear only under new
run ids or in a separate derived folder, so the golden hashes in `baseline/` stay valid.
Every stage after SC emits the output contracts that SC defines, as part of its gate.

## Goal and mandate of every stage (user, 2026-12-24)

**The goal is the best tool of its kind.** Four things have to be true at v1.0:

- a researcher gets from a question to a report without help from the authors;
- every number can be checked, down to the papers and sentences behind it;
- the methods are the best that can be shown to work at the time of the release;
- the comparison with other tools is public, including the parts where litsynth loses.

This is an aim, not a claim. What litsynth says about itself follows from the decision protocol and
from the comparison designed in S3 and run in S7.

**The mandate.** The existing code is a starting point, not a constraint, and the findings listed in
a stage file are the minimum, not the scope. Every stage has the freedom, and the duty, to look
further:

1. **Explore before deciding.** Read the literature without a limit in time, other software (also from
   other fields), and what users of such tools ask for or complain about. Ask what one would build
   today, starting from nothing.
2. **Use every resource there is:** literature search (OpenAlex, Consensus), web search, the source
   code and documentation of other tools, the playbook's agents, both corpora, open data and
   experiments. If a larger effort would help, such as a workflow with many agents, propose it.
3. **Question the stage itself.** Is this step needed? Is it in the right place? Would another
   design make it unnecessary?
4. **Look beyond the stage.** An improvement that belongs elsewhere goes into that stage's file.
5. **Answer every idea in writing,** under "Ideas and exploration" in the stage file: adopt,
   candidate in the pre-registration, moved to Sx, after v1.0 (ET), or rejected, each with a reason
   in one line. The gate fails while the section is blank.
6. **Recommend.** The session report brings the ideas to the user, the most valuable first.

**The limits stay.**

- The decision protocol holds. Looking at data to find ideas is allowed, but such a result is marked
  exploratory, never decides anything, and is named in the pre-registration as already seen.
- The sealed corpus stays sealed, and the reported runs stay reproducible.
- Paid LLM jobs, large downloads and long or heavy computations need the user's yes first.
- An idea that adds a session or changes a goal of v1.0 is the user's decision.

## Nothing is given (user, 2026-12-24)

v1.0 is designed as if from scratch. What the project study used is one candidate among others. That
holds for every method, library, setting and file format, and for the division into parts.

1. **Start from the question, not from the module.** Which question of a reader does this part answer,
   and what would one build for it today? A part without a question goes. A question without a part
   gets one.
2. **Answer the givens.** Each stage file lists what is "Taken as given today", with leads to other
   ways. The stage adds what is missing and answers every row. The gate fails while an answer is blank.
3. **Search everything, test everything that runs.** There is no upper limit on the number of
   candidates. The rules are in "Exhaustive search and testing" below. The set always contains what we
   have, the simplest thing that could work, leaving the step out, and own designs.
4. **Own designs compete in every stage, on the same terms:** the same data, the same tuning effort. Because we
   would be judging our own work, an own design has to beat the best existing option by at least the
   smallest effect size of interest. On a tie, the existing one is used.
5. **What we have gets no bonus.** On a tie the simpler option wins, not the present one.
6. **Choose first, repair later.** A defect in a part that may be replaced is written down, not fixed
   (defect policy below).
7. **Old results bind the tag, not the new code.** The reported runs are reproduced from the tag
   `project-study-final` with its lock file. A test that pins an old output is retired by the decision
   that replaces the part, and the before/after report says so.
8. **Built for other people's questions.** Every stage delivers three things: defaults that work on a
   corpus we have not seen; the settings worth changing, each with its range, when to change it and
   what happens then; and, where it makes sense, a way to plug in another method. A setting that nobody
   should touch is not offered.

### Exhaustive search and testing (user, 2026-12-24)

**Search until nothing new turns up.**

- Places: OpenAlex, Consensus, the web, surveys and benchmarks, GitHub, the package indexes of Python and
  R, Hugging Face, other fields with the same problem, and the citations of every hit in both directions.
  Old methods count as much as new ones.
- The search ends when two rounds in a row, with other words and other places, bring no new candidate.
- A second search by a fresh agent, which does not see the first list, follows. The overlap of the two
  lists shows how much is probably still missing. If each list holds much that the other lacks, the search goes on.
- Every candidate found gets a row in the table "Search and candidates" of the stage file. The gate fails
  while a row has no outcome.

**Test every candidate that can be run.**

- Not a reason to leave one out: that it is old, unknown, slow, unfashionable, hard to install, or likely
  to lose. A licence that forbids shipping it is not one either: it is then the mark to beat.
- The only reason is that it cannot be run: no code and no description to rebuild it from, no access, or
  it still fails after a documented attempt. The row says which.
- Round 1 takes every candidate, with its documented defaults and with the same tuning effort. Later rounds
  add seeds, settings and corpora. A candidate leaves only by the pre-registered rule, on its results,
  never because the list is long. All that the rule cannot tell from the best go on to the end.
- Settings are searched as widely as the methods. The full grid is run where it can be computed. Where the
  combinations are too many, every value and every pair of values occurs at least once, a search goes on
  around the best ones, and the report says which share of the grid was run.
- A candidate found late is added to the pre-registration by a commit of its own and goes through the same
  rounds.
- If the laptop is not enough, the stage proposes other computers, with time and price, instead of a
  shorter list. Only open and artificial corpora may leave the machine, never licensed records.

**Many candidates need stricter statistics.** The more methods compete, the easier one wins by luck. S3
works out how many corpora are needed for the number of candidates, and the winner is measured again on fresh
corpora that played no part in the choice.

**What we may say afterwards:** "the best of the N methods that could be found and run by this date",
with the full list published, the ones that could not be run included.

### Structure, going back, and what still binds

**Structure.** SB, one short session before S1, drafts the parts and what passes between them, and
settles only what S1 needs. Each stage then designs its own part and may move, split or merge code. Three
checkpoints (C1 after S3, C2 after S6, C3 after S8; described in `stages/SB.md`) ask whether the
structure still fits. The public interface is fixed only in S12a.

**Going back.** Any stage can reopen an earlier decision, its own or another's.

- The finding goes into the section "Going back" of the stage that owns the decision, with its evidence.
- Unless it blocks the work, it waits for the next checkpoint, so that the review does not go in circles.
- If the stage is reopened, its status line says "reopened" and the method loses its decision in the
  register. The new question gets its own pre-registration, and the stored experiment is run again with
  the new candidate.
- Every later decision that rests on the old one is listed, and either repeated or marked as not
  affected, with the reason.

**What still binds.** The decision protocol and the statistics below. Reproducible, transparent, no
silent fallback: these are what the tool is for. LLM features stay opt-in and logged, and no default
needs a paid service. Licences and privacy. The default has to run on a laptop (targets in S3). That
limits what becomes the default, not what is tested: a heavier winner becomes an option.

## Decision protocol (every method step)

Each method step, analytic figures included, gets a **method card** (`docs/methods/<id>.md`)
and an entry in `docs/methods/register.yaml`.

1. **Purpose.** Which question of a literature reviewer it answers, and what breaks if it
   is removed.
2. **Current state.** file:line, and every parameter with its source: config key,
   hard-coded literal, or library default.
3. **Candidate set.** Every candidate that the exhaustive search found and that can be run, own
   designs included, and always "remove it". The claim is "best of the candidates found and run by
   this date", never "best available".
4. **Pre-registration**, written into `stages/Sx.md` and **committed on its own before
   anything runs**, so the git history proves the order. It fixes:
   - one primary endpoint;
   - guardrail criteria, each with a non-inferiority margin;
   - the smallest effect size of interest (SESOI); equivalence claims use TOST;
   - the Holm family (the primary-endpoint comparisons within that decision);
   - the tie rule: the simpler option wins; being the current default is no argument;
   - the transparency rubric;
   - the rule by which a candidate leaves between rounds;
   - the compute plan: expected time, where it runs, cost. It is an estimate, not a cap.
5. **Evidence.** Literature notes and experiments. Every number traces to a manifest in
   `data/experiments/<id>/`. The id is `<stage>_<name>` (for example `S1_dedup`), the
   pre-registration names it, and its `manifest.json` records `started_at` (ISO 8601 with a
   time zone), so a script can compare the two times.
6. **Decision.** Keep, change the default, replace, expose as an option, or remove, with the rule
   that decided it. Result-changing decisions go to the user for sign-off.
7. **Tests in four tiers:**
   1. correctness on hand-computable cases;
   2. invariants (property-based);
   3. recovery of known structure on synthetic data;
   4. regression against golden outputs, with numeric tolerances across macOS and Linux.
8. **Documentation.** Each config comment states the value, the reason and the evidence
   file. Each citation is verified and logged in `REFERENCES.md`.

**Defect policy** (revised 2026-12-24). A defect is written into the stage that owns the part, and is
fixed there once the part is known to stay. It is fixed at once only if it could silently falsify the
evidence that decisions rest on, lose data, or stop a stage from working. Such a fix leaves the results
at the reported settings unchanged, comes with a regression test, and is logged under "Defect fixes".
Fixes that change results are always decided in their stage, through the protocol above.

## Statistical conventions

- **Rounds.** All candidates with 10 seeds on subsamples; then 30 seeds for every candidate that the
  pre-registered rule cannot tell from the best, however many these are.
- **Resampling** is subsampling without replacement. Never bootstrap texts: duplicates
  inflate co-occurrence counts and phrase detection.
- **Topic comparisons** are K-matched or report K. No single weighted composite score.
- **Across-dataset tests** (Demšar 2006; Benavoli et al. 2017) use the ≥ 20 V1
  semi-synthetic corpora as the datasets.
- **Outliers.** BERTopic's −1 counts as its own class in every AMI and ARI, and coverage
  is reported separately.
- **Multiverse.** The full grid where it can be computed; otherwise every pair of values at least once,
  and the share that was run is reported.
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
work, defined by a keyword query). Its hash is logged and it is **opened only in S12b**.
Headline claims rest on it plus V1, because flow, wilden and flow-open are all in-sample.

## Stage order

Revised 2026-12-10 by the strategy review and signed off on 2026-12-23 (D1–D7 in
`strategy/README.md`; bold rows are new). Each stage file has a section "Added by the
strategy review" with its share of the new scope. Revised again on 2026-12-24: SB and the checkpoints
are new, S4 to S6 are named after the question they answer, and S5 is an open contest. SB may change
the order once more. The user signed this revision off the same day.

| # | Stage | Sessions | People |
|---|---|---|---|
| S0 | Setup, environment, baseline, ledger, licence, literature intake | 1–2 (done) | Tobias (licence) |
| **S0b** | **Go public: history audit, public repository, CI, community files, AGENTS.md, pre-release 0.3** | **1** | — |
| **SB** | **Blueprint: users and their questions, the parts and what passes between them, what is settled and what stays open** | **1** | — |
| S1 | Data: retrieval, curation, ingestion, OpenAlex (identifier-first schema, frozen inputs, coverage report, corpus recipes, wilden-open), sealed corpus, run identity, open test corpus | 4 | Domain expert: borderline sample |
| **SU** | **Dependency upgrade: newer packages and Python 3.14, with a before/after comparison of the results** (added 2026-12-24) | **1–2** | — |
| S2a | Preprocessing: defects, parse cache with sentence offsets, harness | 1 | — |
| S3 | Yardstick, statistics, uncertainty conventions, validation kit V1–V7, LLM judge, design of the comparison with other tools | 3–4 | Domain expert + 2nd rater: calibration |
| **C1** | **Structure checkpoint** (`stages/SB.md`) | **part of one** | — |
| **SC** | **Output contracts: JSON Schemas for manifest, provenance, uncertainty and CLI envelope; reporting-guideline field map; export formats** | **1–2** | — |
| S2b | Preprocessing decisions (multiverse, judged with S3); provisional until C2 | 1–2 | — |
| S4 | Concept map: which concepts belong together (today Track A, co-occurrence) | 2–3 | — |
| S5 | Themes, part 1: open contest of every method that can be found and run (today's Tracks B and C included), own designs too | 2–3 or more | — |
| S6 | Themes, part 2: all that are left after S5, in depth, with encoders, settings, stability and labels | 2–3 | — |
| **C2** | **Structure checkpoint; the preprocessing is confirmed or reopened** | **part of one** | — |
| S9 | Bibliometrics (before S7, which needs its clusters; + cross-criterion relatedness, stability, exports) | 3–4 | Tobias informed |
| S7 | Cross-method synthesis, text–citation crosswalk, open-vs-licensed agreement, comparison with other tools, replication and analysis scripts | 1–2 | Domain expert + 2nd rater: blind topic review |
| S8 | Temporal and diachronic (+ usage-level change candidate, intervals) | 2 | Domain expert: drift plausibility |
| **C3** | **Structure checkpoint** | **part of one** | — |
| S10 | LLM layer as a logged annotation layer (Track D, labels, narratives, AI-use disclosure) | 1–2 | Domain expert: coding sample |
| S11 | RAG / Q&A (+ citation resolution check, retrieval for MCP) | 1–2 | Domain expert: query set |
| **S12a** | **Interfaces: JSON CLI, Python API, read-only MCP, `litsynth report`, exports, licence-aware bundles, run explorer, hosted demo, orchestration** | **2** | — |
| **S12b** | **Release: joint robustness as a specification curve, sealed corpus, v1.0 runs, open-data tutorial, release criteria, JOSS/pyOpenSci, paper outline** | **3** | 2nd rater: GLOBAL check |
| **SR** | **Release track, alongside: pre-releases after S1, S6 and S9; pilot users; changelog** | **—** | pilot users, when the user decides |
| **ET** | **Extensions after v1.0 (E1–E9), each through the protocol and a local gold set** | **—** | Domain expert (E2), when the user decides |

At least 39–46 sessions: 36–42 before 2026-12-24, plus SB (1), the wider S5 (1) and the three
checkpoints (1–2). Not included, and not small: the exhaustive search and testing in every stage, the
other additions of 2026-12-24 (each stage file lists its share) and reopened stages. How much they add
depends on how many candidates the searches find, so each stage gives its own estimate after its search.

## S0b in short

S0b made the repository public and changed no method and no result. It has no stage file here.

- **History.** This repository starts from a cleaned copy of the private development history.
  Stored notebook outputs, private working notes, local paths and the names of people who had
  not been asked were removed from every commit; a few sentences and commit messages were
  reworded. Lines naming an AI tool as co-author were removed from the messages; the use of AI is
  stated in [CONTRIBUTING.md](../../CONTRIBUTING.md#ai-assistance) instead. The number of commits,
  their dates and their authors are unchanged, their ids are not.
- **Reproducibility.** `src/` and `config/` are byte-identical to the private repository at the
  tags `project-study-final` and `v0.2-pre-review`, so the reported run ids still follow from them.
- **Added.** CI on Linux and macOS with Python 3.12 and 3.13, `requirements/lock-linux.txt` and
  `lock-macos-py313.txt`, CONTRIBUTING, GOVERNANCE, a code of conduct, issue templates and
  `AGENTS.md`. Python 3.14 waits for the dependency upgrade (stage SU).
- **Fixed.** Rankings with tied values depended on the processor. Every platform now gives the order
  of the reported runs (`src/litsynth/ordering.py`).

## Session playbook

| Setting | Recommendation |
|---|---|
| Scope | One stage, or one part of a multi-session stage. Always a new session. A stage with several sessions starts with a list of its parts, each with its own result. |
| Model | Opus for the main thread; fast mode off. |
| Effort | high by default; xhigh for S3, S4, S6, S8, S9. |
| Start | Plan mode with the kickoff prompt below. The pre-registration gets its own commit before anything runs. |
| After approval | Accept edits on one branch per stage (`s1-data`, `su-upgrade`, ...), merged into `main` through a pull request with green CI, by a merge commit: a squash would erase the order of pre-registration and experiments. Long runs go to the background. Claude never pushes. |
| Literature | One Sonnet agent per paper, using the note template in `literature/README.md`, in waves of ≤ 8. For more papers, ask for a workflow. |
| Exhaustive search | A workflow with many agents, one per place or family of methods, then the independent second search. The kickoff prompt asks for it. |
| Code agents | ≤ 2 Explore agents, only for wide scopes. Small lookups inline. This limits reading our own code, not the search. |
| Review agent | At stage end, one fresh Opus agent gets the code and outputs (not the conclusions) and tries to break each decision. Answers go under "Adversarial review". |
| End of session | Ledger, register and cards updated; `pytest -q` and `ruff check src tests scripts` green; a commit; result-changing decisions listed for sign-off; the session report below. |

**Kickoff prompt** for the method stages (replace Sx).

> Methods review, stage Sx. Read docs/methods-review/README.md, stages/Sx.md, the Sx part
> of inventory/ and the literature notes it lists. Read the code of every method in scope
> in full. Then, in plan mode: (1) explore, following "Goal and mandate of every stage" and "Nothing
> is given": recent literature, other tools, user needs, and what you would build today from nothing,
> own designs included. Use every resource you have. Use a workflow with many agents for the search and
> follow "Exhaustive search and testing": no limit on the number of candidates, every one that can be run
> gets tested, and every one gets a row in "Search and candidates". Answer the table "Taken as given today" and add
> to it. Log each idea with an answer, and tell me which ones you recommend, what they cost, and which
> earlier decision they would reopen; (2) draft the method cards (purpose, current state, candidate set); (3) pre-register
> the experiments: primary endpoint, guardrails and margins, SESOI, Holm family, tie rule,
> transparency rubric, the rule by which candidates leave, compute plan; (4) list any literature still missing as one full list and
> stop until I confirm the PDFs are in docs/reference/methods/. No claim without file:line or a
> verified source.

**Session report.** Every session ends with this report, in this order. No part is left out;
"none" is an answer.

> **Done.** What changed, each item with its evidence: commit, test output, experiment id or file.
>
> **Not done.** What was planned but is unfinished, skipped or failed, and why.
>
> **Risks and doubts.** What could be wrong, how likely that is, and what would show it.
>
> **Ideas.** New ideas for this stage and for others, the most valuable first, with the answer each
> one got.
>
> **Decisions for the user.** Everything that waits for sign-off, each with a recommendation.
>
> **Next step.** Where the next session starts.
>
> **Gate.** The output of `python scripts/review/check_stage.py Sx`.

## Gate at the end of every stage

`python scripts/review/check_stage.py Sx` checks the parts of this gate that leave a trace in
files and in the git history: no blank section, an answer to every given, a dated sign-off, a decision and a card for every
method, and every experiment pre-registered in an earlier commit of its own. A test applies it to
each stage whose status line says "done", so CI fails if a stage is closed too early. The script
cannot judge whether a decision is right; that is what the review agent and the user are for.

- Every in-scope `register.yaml` entry has a decision, a complete card, tests in each
  applicable tier, and verified citations.
- Every idea in "Ideas and exploration" and every row of "Taken as given today" has an answer.
- The search is logged and ended by its own rule, the second search was independent, and every candidate
  found was run or could not be run, with the reason.
- The settings a user can change are documented: range, when to change it, what happens then.
- The pre-registration commit is older than the experiment commits.
- `pytest -q` and `ruff check src tests scripts` pass.
- Every result change has a before/after report.
- The review agent's objections are answered in the stage file.
- The user has signed off.

## Release criteria (S12b)

Revised 2026-12-10 (strategy report, release-criteria table); signed off 2026-12-23.

1. Every in-scope `register.yaml` entry is decided, with a complete card, all applicable
   test tiers and verified citations.
2. V12 kills ≥ 80% of mutants in the pure-math functions.
3. The judge's and the raters' α are reported.
4. flow-open, wilden-open and the sealed corpus rebuild from frozen OpenAlex JSON on clean
   Linux and macOS clones; their run ids are pinned in tests.
5. flow and wilden re-run from the Scopus exports; their DOI lists (not EIDs) are
   published; the open-vs-licensed agreement report is published.
6. Every headline output carries the contract's uncertainty fields, or a documented
   reason why it is exact.
7. Every map element resolves to its papers through the provenance records, and Track A
   concepts to sentence offsets.
8. `litsynth report` yields a methods paragraph, GLOBAL and BIBLIO checklists, an AI-use
   disclosure and a data statement; the second rater can locate every GLOBAL methods
   item from it.
9. Every CLI command's `--json` output validates against the published schemas; the
   read-only MCP server passes a scripted agent task suite; an agent answers "which
   methods, which settings, how stable" from `methods_manifest.json` alone.
10. The shareable bundle contains no licence-restricted field.
11. `pip install litsynth` works on Linux and macOS with Python 3.12 and 3.13; CI is green
    on GitHub; Zenodo DOI; CITATION.cff.
12. Every LLM output is logged with model id, prompt hash and output hash; a cost estimate
    precedes every Batch submission; no LLM output enters a deterministic run id.
13. At least six months of public history at JOSS submission; CONTRIBUTING, governance
    statement, AI-assistance disclosure and CRediT list in place.
14. The open-data tutorial runs end to end, and the hosted demo serves a precomputed open
    run.
15. No stale config comment remains.
