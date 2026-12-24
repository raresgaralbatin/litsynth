# Contributing to litsynth

Thank you for helping. Questions, bug reports, ideas and pull requests are all welcome.

## Ask or report

Open an [issue](https://github.com/raresgaralbatin/litsynth/issues) and choose a template. For a
bug, give the command, the full error message and the output of `litsynth --version`.

**Do not post licensed data.** Records from Scopus or Web of Science, abstracts above all, must
not appear in issues, pull requests, tests or notebooks. Describe the record, or invent a similar
one.

## Change code

1. For anything larger than a small fix, open an issue first, so that we agree on the approach.
2. Set up the environment ([docs/getting-started.md](docs/getting-started.md)) and optionally run
   `pre-commit install`.
3. Work on a branch and add tests ([docs/testing.md](docs/testing.md)).
4. Run `ruff check src tests scripts` and `pytest -q`. Many tests skip without the data and the
   models; that is expected.
5. Open a pull request against `main`. CI must pass.

[AGENTS.md](AGENTS.md) lists the design principles and code conventions. It is written for coding
agents, but the rules are the same for everyone.

## Change a method

Changes to an algorithm, a default or a stop list can change published results. They go through
the [methods review](docs/methods-review/README.md), so start with a "Method question" issue that
names the method, your proposal and the evidence for it.

## AI assistance

AI tools are allowed. Say in the pull request where you used them. You are responsible for the
change: understand it, test it, and check every reference against its source.

Do not list an AI tool as an author or co-author, also not in a `Co-Authored-By` line: authors are
the people who answer for the work. Parts of litsynth's own code and documentation were written
with the help of Claude (Anthropic).

## Licence

Contributions are published under the [MIT licence](LICENSE).
