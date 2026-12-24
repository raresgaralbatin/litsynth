# SC: Output contracts

Status: not started. Added by the strategy review (2026-12-10, signed off 2026-12-23);
runs after S3 and before S2b. It changes no result. It defines what every later stage must
emit, so that uncertainty, provenance and reports are built into the
tracks rather than retrofitted in S12.

**Why here.** The uncertainty fields must follow the statistical conventions S3 fixes,
and every method stage after SC emits the contracts as part of its gate. If the fields
were defined in S12, every track built in S4–S11 would have to be reopened (strategy
report, section "Retrofitting contracts in S12 would reopen every track").

## Findings to verify and decide

- **Four JSON Schemas**, versioned and published with the package:
  1. **`methods_manifest.json`** per run: register snapshot, parameters with their
     sources, library and model revisions, seeds, stability summary, limitations, and
     the reporting fields below. The S3 experiment-harness manifest is a superset of
     this format, so there is only one.
  2. **Provenance records:** map element (concept, community, topic, cluster, path,
     table cell) → paper ids → sentence offsets where the text allows it (offsets from
     the S2a parse cache).
  3. **Uncertainty fields:** value, interval, method, number of draws, resampling unit,
     seed list. Conventions from S3: subsampling without replacement for text; the
     resampling of citation networks is decided in S9.
  4. **CLI envelope** for `--json`: run id, status, output paths, warnings, cost (LLM
     features), schema version.
- **Register fields the reports need:** formula, citation, limitations, uncertainty
  method and default per register entry (`../../methods/register.yaml`).
- **Reporting-guideline map:** every item of GLOBAL (28 items), BIBLIO (20 items),
  PRISMA-S and the joint Cochrane–Campbell–JBI–CEE statement on AI points to the manifest
  field that answers it. Items that need the author's input are flagged, never invented.
  The search query and export date become curation-config fields (GLOBAL 3.5–3.6,
  PRISMA-S); S1 adds them.
- **Export formats:** VOSviewer map/network JSON, GEXF/GraphML, Pajek, tidy CSV,
  BibTeX/RIS of the corpus. Bibliographic exports are written from the source data to
  disk, never re-typed by a model.
- **Licence tags:** the field-level tags from S1 decide what a shareable bundle may
  contain.
- **Output rule.** New output types appear only under new run ids (methods version ≥ 1)
  or in a separate derived folder; the golden hashes of the reported runs stay valid.
- **Tests:** schema validation in CI; a hand-computable fixture run (V1-style toy corpus)
  whose manifest, provenance and uncertainty files are checked field by field.

### Added on 2026-12-24 (S0 review and the goal of v1.0)

Objection numbers (O8 and so on) refer to the review table in `S0.md`.

- **Input list.** A schema for the list of run inputs that S1 designs, and for the output of
  `litsynth diff`.
- **State of every stage in the manifest:** done, skipped or failed, with time and peak memory. Today
  a failed temporal, diachronic or paper-index stage is only logged, and the run still ends with
  "PIPELINE COMPLETE" (`pipeline/runner.py`, `_guarded`; O10).
- **"Is there structure at all?"** as a field users see: the headline structure of each track next to
  the same measure on a null model (V3), so that a corpus without clear topics is reported as such.

## Taken as given today
<!-- README, "Nothing is given". The list is a start: add what else the code or this file takes for
granted. Leads are starting points for a search, not checked. The gate fails while an answer is
missing. -->

| # | Given | Look at instead (leads, unchecked) | Answer |
|---|---|---|---|
| G1 | Our own JSON formats | Existing standards such as RO-Crate, W3C PROV and Frictionless data packages, alone or as a base | |
| G2 | One format per track | One common form for themes from any method, decided in SB | |
| G3 | The reporting guidelines on the list are the right ones | What journals and reviewers in different fields ask for today | |

## Ideas and exploration
<!-- Filled in before the pre-registration (README, "Goal and mandate of every stage"). First what
was looked at: literature, other tools, user needs, what one would build today from nothing. Then one
line per idea: idea | answer (adopt / candidate / moved to Sx / ET / rejected) | reason. -->

## Search and candidates
<!-- README, "Exhaustive search and testing". First the search log: round | place | words | date | new
candidates; then the overlap with the independent second search. Then one row per candidate found, with
no upper limit. Outcome: result of the last round it reached, or why it cannot be run.
| Candidate | Source | Kind | Outcome |
|---|---|---|---| -->

## Method cards in scope
<!-- contracts.output_schemas, contracts.reporting_map, uncertainty.element_stability,
provenance.element_links, pipeline.methods_manifest, exports.formats. -->

## Literature for this stage
<!-- L1209 GLOBAL, L1210 BIBLIO, L1211 joint statement on AI, L108 PRISMA-S, L1213 tool
design guidance for agents. -->

## Pre-registration
<!-- Not applicable unless a schema choice is settled by an experiment. -->

## Evidence
<!-- Schema files, fixture run, guideline map. -->

## Decisions
<!-- Per contract: fields, versioning, what is required and what is optional. -->

## Defect fixes (result-neutral)
<!-- Fixes that leave results at the reported settings unchanged, each with its test. -->

## Adversarial review
<!-- The stage-end review agent's objections and the answers. -->

## Going back
<!-- A later finding that could change a decision of this stage: date | what | evidence | outcome. -->
None yet.

## Sign-off
<!-- Date, what was signed off, by whom. -->
