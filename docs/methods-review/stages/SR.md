# SR: Release track (alongside the stages)

Status: added by the strategy review (2026-12-10, signed off 2026-12-23); starts with
S0b. It is not a stage with a gate. It is a log of public releases and of outside
feedback, kept up to date at the end of the stages it names.

**Why.** JOSS (January 2026) looks at development history and at evidence of impact:
publications using the software or external adopters. Research software projects with
downstream users tend to live longer, and newer, academic-led ones tend to die sooner
(Malviya Thakur et al. 2025 and 2026, in
`../strategy/research_notes/Litsynth strategy and roadmap/adoption_and_sustainability.md`).
Public pre-releases build that history while the review runs.

## Plan

| Release | After | Contents |
|---|---|---|
| 0.3.0 | S0b | Public repository, CI, community files, licence, pinned models |
| 0.4.0 | S1 | OpenAlex path, identifier-first schema, coverage report, corpus recipes; `pip install litsynth` and a tutorial on open data, so that people outside the project can use it |
| 0.5.0 | C2 | Concept map and themes with stability and provenance outputs |
| 0.6.0 | S9 | Bibliometrics with cross-criterion relatedness and exports |
| 1.0.0 | S12b | Release criteria 1–15 met |

Each pre-release gets a changelog entry and a tag. Pre-releases make no claim about
methods that are still under review; the README says which stages are done.

## Pilot users

Two or three outside researchers run the open-data tutorial and file issues. From 0.4.0 on this is
possible, and early feedback can still change the design. Each pilot gets one task, from a question
to a report without help, and the log says where they got stuck. Who and
when is the user's decision. The domain expert's group and other university chairs are candidates, to be
approached only when the user says so.

## Log
<!-- Date | release or feedback | what changed or what was learned | issue link. -->

| Date | Release or feedback | What changed or was learned |
|---|---|---|
| 2026-12-24 | 0.3.0 | Repository made public; first public pre-release (S0b); no method or result changes. The six months of public history that JOSS asks for count from this day, so the earliest submission is 24 June 2027 |
