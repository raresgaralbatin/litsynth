# Strategy review (2026-12-10): what the tool should become

Status: **signed off by the user on 2026-12-23**: D1–D7 as recommended below, and the
revised stage order. One condition was added to D2 the same day, after the sign-off (see
D2), and D4 was reversed on 2026-12-24 (see D4). Nothing here changes a result:
result-changing choices are still decided in their stage, through the
protocol in `../README.md`.

| Path | Holds |
|---|---|
| `reports/Litsynth strategy and roadmap.md` | The report: positioning, capabilities, data strategy, interfaces, publication, risks, programme changes. Every recommendation is tagged [E] evidence, [J] judgement or [E/J]. |
| `research_notes/Litsynth strategy and roadmap/` | Seven sourced research notes (bibliometric tools, text-analysis tools, AI review assistants, reviewer needs and standards, open scholarly data, methods frontier, adoption and sustainability), retrieved 2026-12-10 |

The scope extension was asked for before S1. The aim is a tool that researchers in many
fields and AI agents want to use, larger in scope than bibliometrix and Leximancer, but
transparent and configurable. Every method must still be the right one, with argued
parameters.

## The position

litsynth becomes the **auditable field map**. A frozen corpus becomes text and citation
structure in which:
- every number carries an interval;
- every map element links to its papers (and, for concepts, its sentences);
- text and citation clusters are compared, not merged;
- every run writes its own methods paragraph, reporting checklist and AI-use disclosure.

People reach it through the CLI, the dashboard and reports. Agents reach it through
JSON and a read-only MCP server.

The research found no comparator that does any of this:
- bibliometrix and VOSviewer keep the best of several random clusterings and report no
  stability;
- Leximancer's own guide calls its maps stochastic and "indicative";
- only 20–24% of top-cited bibliometric reviews report even a software version.

The rigour the review builds to choose methods is therefore also the product, provided
it is exported as output.

"Bigger than bibliometrix" is reachable at v1.0 in **scope and rigour**, not in reach.
bibliometrix's ~440k CRAN downloads a year come from a no-code app, a spin-off company
and summer schools, built over eight years. The first realistic adoption target is to
overtake Leximancer's citation rate (79 citations in 2025, and falling).

## v1.0 capabilities added by this review

| # | Capability | Stage that builds it |
|---|---|---|
| 1 | **Uncertainty layer:** stability of each cluster and topic on paper subsamples, consensus partitions, intervals on prevalence, drift and centrality, and a specification curve of the headline findings | SC defines it; S4–S9 emit it; S12b adds the curve |
| 2 | **Report generator:** methods paragraph, GLOBAL and BIBLIO checklists, PRISMA-style curation flow, AI-use disclosure, limitations from the method cards, data statement, citation string | SC (field map), S12a (`litsynth report`) |
| 3 | **OpenAlex path:** frozen raw JSON in the run id, identifier-first `Paper`, coverage report, open rebuild of the licensed studies (flow-open, wilden-open) | S1, S7 |
| 4 | **Provenance:** every map element resolves to its papers; Track A concepts also to sentence offsets | S2a (offsets), SC (schema), S4–S9 |
| 5 | **Crosswalk** of text and citation structure, with an agreement statistic, a null model and an interval | S9, S7 |
| 6 | **Interfaces:** `--json` everywhere, stable Python API, read-only MCP, exports (VOSviewer JSON, GEXF/GraphML, Pajek, CSV), licence-aware bundles, a read-only run explorer and a hosted demo | SC, S12a |

**Not in v1.0** (extension track `stages/ET.md`, each behind a local gold set): reception
analysis of the focal work, LLM concept induction, construct networks, living-review
diffs, a hybrid text-and-citation map, full text, multilingual text, and a GUI that builds
runs.

## Revised stage order

S0 (done) → **S0b** → S1 → S2a → S3 → **SC** → S2b → S4 → S5 → S6 → S9 → S7 → S8 → S10 →
S11 → **S12a** → **S12b**. **SR** (release track) runs alongside throughout, and **ET**
(extensions) follows v1.0. The estimate grows from about 30–34 sessions to about 35–40
with the deferrals in D4 (37–42 without them). The table in `../README.md` gives the
details. On 2026-12-24 **SU** (dependency upgrade) was added between S1 and S2a, **SB** (blueprint)
before S1, and three structure checkpoints. The table in `../README.md` is the current order.

## Decisions (signed off 2026-12-23)

| # | Decision | Decided | Why |
|---|---|---|---|
| D1 | Adopt the position and the v1.0 definition: validated, auditable, open-reproducible, agent-readable. Frontier items wait for v1.x/v2 behind gold sets. | **Yes** | It is the gap the research documents, and it reuses what the review builds anyway |
| D2 | **Go public now** (S0b), so that JOSS's six-month public-history rule (January 2026) is met at release | **Yes, as a new public repository holding only the `methods-review` lineage, after its history is cleaned** | Cheapest high-value step: the clock runs during S1–S12 instead of after v1.0. The history is cleaned in a separate clone first. |
| D3 | Change the `Paper` schema: a typed identifier map (DOI, OpenAlex, S2, EID, UT), references as resolved ids or raw strings, a licence tag per field. This amends design principle 1. | **Yes, in S1** | Needed for OpenAlex, deduplication and shareable bundles |
| D4 | Defer to v1.x: the alternative topic models (FASTopic, CTM, TopicGPT-style), local and key-route main paths, and optionally dynamic BERTopic. This narrows "one full pass". | **Yes** on 2026-12-23. **Reversed by the user on 2026-12-24:** no method is given, so all of them compete in S5, S8 and S9. Only what wins is built | The deferral paid for the added scope, but it would have kept BERTopic without a contest |
| D5 | leidenalg and python-igraph (GPL): keep them as required dependencies, or move them to a `litsynth[leiden]` extra | **Keep required** (the report proposes the extra) | Leiden is the default of two tracks; an MIT-clean core that cannot run its own defaults is worse. GPL duties apply only to bundles such as the Docker image, as the README already says. In either case, never fall back silently to Louvain. |
| D6 | A read-only MCP server over finished runs in v1.0 (the critique proposed deferring it) | **Yes** | Thin wrapper once SC's contracts exist; no science-mapping MCP server exists yet |
| D7 | gensim (LGPL, no push since November 2025, broken by SciPy 1.13 once): own NPMI phrase scoring (S2b) and own coherence (S3) become pre-registered candidates. Dropping gensim would amend the tech stack in CLAUDE.md. | **Heads-up only**; decided in S2b/S3 | Dependency risk, but only evidence can justify a swap |

## Where this ledger departs from the report

- **D5:** keep Leiden's dependencies required (above).
- **Identifier lists published with licensed runs are DOI lists, not Scopus EIDs.** EIDs
  are Scopus identifiers; Elsevier's terms forbid displaying Scopus data outside the
  scholarly work. Records without a DOI are listed by title and year.
- **The hosted demo shows structure, titles, identifiers and links.** Abstract text
  appears only as short snippets. OpenAlex stores abstracts as inverted indexes "due to
  legal constraints", so reconstructed full abstracts are not republished in bulk.
- **People:** pilot users (SR), the second rater's GLOBAL check (S12b) and the domain
  expert's coding are scheduled only when you decide to involve them.
- **Resampling** stays subsampling without replacement for anything computed from text,
  as the report also concludes. CWTS-style edge-weight resampling is pre-registered only
  as a candidate for citation networks in S9.

## What stays fixed

These are rules of work, not choices of method. Methods, libraries and structure are open ("Nothing is
given" in `../README.md`). All standing rules and the decision protocol stay:
- pre-registration before experiments;
- never tuning and evaluating on the same metric and data;
- no composite score;
- LLM features opt-in and logged, with the Batch API for bulk work;
- the reported 2026 runs stay reproducible;
- your sign-off on every result change.

One rule is added: **new output types (stability, provenance, reports) appear only under
new run ids or in a separate derived folder.** The golden hashes in `../baseline/` then
stay valid.
