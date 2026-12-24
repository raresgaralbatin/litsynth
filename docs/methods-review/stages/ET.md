# ET: Extensions after v1.0

Status: added by the strategy review (2026-12-10, signed off 2026-12-23). Nothing here is in v1.0. Each item
enters through the decision protocol in `../README.md` (method card, candidate set with
"remove it", pre-registration, four test tiers). **The rule:** a frontier item ships only
as an opt-in module, with a local gold set and reported agreement. The evidence for each
item is in the strategy report (capability table, rows 11–17) and in
`../strategy/research_notes/Litsynth strategy and roadmap/methods_innovation_frontier.md`.

| # | Extension | Why it is not in v1.0 | Gate before it ships |
|---|---|---|---|
| E1 | **Living-review diff** between two runs (new papers, changed clusters, moved concepts) | Needs the v1.0 contracts and stable ids first | Metamorphic tests on V4-style corpora |
| E2 | **Reception analysis of the focal work**: which concept of the focal work a citing sentence invokes, its function, and change over time; citing sentences from Semantic Scholar | Citation-intent models reach about 0.87 macro-F1 on three classes but about 0.69 on six; commercial supporting/contrasting labels scored F 0.0–0.58 in an independent test | A double-coded gold set (domain expert + second rater), shared with the S10 coding protocol; possibly its own flow-domain paper |
| E3 | **Hybrid text-and-citation map** | Text and citation partitions overlap only weakly; v1.0 compares them (crosswalk) instead | Cross-criterion evaluation as in S9 |
| E4 | **LLM concept induction and goal-driven clustering** (LLooM, TopicGPT-style) | LLM topics become generic on domain corpora and hallucinate without supervision (Li et al., ACL 2025) | V10 judge plus human raters; a different model family from the judge |
| E5 | **Construct–relationship networks** and evidence maps (constructs, hypotheses, mediators, moderators) | 79% recall for constructs, but 39% for full hypotheses (HICSS 2025) | Gold set of coded abstracts in the target field |
| E6 | **Text-based novelty**, link-prediction gap candidates; disruption index only with guard-rails | Disruption trends are contested (Nature 2026 comment and reply); the index is biased by reference-list growth | Within-corpus comparison only; never a headline |
| E7 | **Full-text enrichment** (derived features only, never redistributed text) | Licences; GROBID-style parsing quality; legal review | Licence tags from S1 |
| E8 | **GUI that builds runs** | Adoption needs it (biblioshiny pattern), but it rests on stable interfaces. S12a looks at it again after the first pilot users | S12a API and contracts frozen |
| E9 | **Zotero/RIS input and OSF protocol export** | Convenience, after the core | Round-trip tests |

D4, which deferred the alternative topic models and the local and key-route main paths to v1.x, was
reversed on 2026-12-24: they compete in S5 and S9. TopicGPT-style models (E4) take part in S5 as well.

**Alternatives are not extensions.** Where an item is another way to do what a v1.0 part does (E3 for the
maps in S7 and S9, E4 for concepts and themes in S4 and S5), it is tested there like any candidate. The
gold sets in the table apply before it ships.

**This list is not closed.** A stage may propose to move an item into v1.0 if its exploration shows that
the tool needs it. The gate in the table then applies there. The user decides.
