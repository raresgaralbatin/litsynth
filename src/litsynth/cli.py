"""The ``litsynth`` command line.

    litsynth datasets                       registered corpora and their current run ids
    litsynth run DATASET                    full text-mining pipeline
    litsynth temporal|diachronic|index DATASET   one post-processing stage of a run
    litsynth bibliometrics DATASET          citation networks (coupling, co-citation, main path)
    litsynth runs list | runs show RUN_ID   inspect runs on disk
    litsynth models list | models download  Hugging Face models named in config/
    litsynth ask "QUESTION"                 retrieval-augmented Q&A over a run
    litsynth dashboard                      Streamlit dashboard

Every command takes a dataset name from config/datasets.yaml; the run directory
follows from the run identifier, so no command needs a hard-coded run id.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys

import click
from rich.console import Console
from rich.table import Table

from litsynth import __version__
from litsynth.paths import OUTPUTS_DIR, PROJECT_ROOT

console = Console()


def _canonical_dataset(_ctx: click.Context, _param: click.Parameter, value: str) -> str:
    """Click callback: map a dataset name or alias to its canonical name, or fail as usage."""
    from litsynth.datasets import get_dataset

    try:
        return get_dataset(value).name
    except KeyError as exc:
        raise click.BadParameter(str(exc.args[0])) from exc


_DATASET = click.argument("dataset", callback=_canonical_dataset)
_RUN_ID = click.option("--run-id", default=None,
                       help="Use this run instead of the dataset's current run.")


def _resolve(dataset: str, run_id: str | None) -> tuple[str, str]:
    """Canonical dataset name and the run id to operate on."""
    from litsynth.datasets import get_dataset

    return dataset, run_id or get_dataset(dataset).run_id()


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(version=__version__, prog_name="litsynth")
@click.option("-q", "--quiet", is_flag=True, help="Only warnings and errors.")
def cli(quiet: bool) -> None:
    """Computational literature synthesis: topic models and citation networks."""
    logging.basicConfig(
        level=logging.WARNING if quiet else logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )


# ---- datasets and pipeline --------------------------------------------------


@cli.command("datasets")
def datasets_cmd() -> None:
    """List the registered datasets (config/datasets.yaml) and their run ids."""
    from litsynth.datasets import load_registry

    table = Table(title="Datasets")
    for col in ("name", "run_id", "outputs", "data", "aliases"):
        table.add_column(col, style="bold cyan" if col == "name" else None)
    for ds in load_registry().values():
        present = ds.data.exists()
        rid = ds.run_id() if present else "—"
        has_out = "yes" if present and (OUTPUTS_DIR / rid).is_dir() else "no"
        data = str(ds.data.relative_to(PROJECT_ROOT)) + ("" if present else "  [missing]")
        table.add_row(ds.name, rid, has_out, data, ", ".join(ds.aliases))
    console.print(table)


@cli.command("run")
@_DATASET
@click.option("--skip-bertopic", is_flag=True, help="Skip the BERTopic track.")
@click.option("--only-fast", is_flag=True,
              help="Ingestion, preprocessing, co-occurrence and classical only.")
@click.option("--research-classical", is_flag=True,
              help="Fit LSA and LDA next to NMF (method comparison; slow).")
@click.option("--no-llm", is_flag=True, help="Skip the diachronic LLM narratives.")
def run_cmd(dataset: str, skip_bertopic: bool, only_fast: bool,
            research_classical: bool, no_llm: bool) -> None:
    """Run the full text-mining pipeline on DATASET."""
    from litsynth.datasets import get_dataset
    from litsynth.pipeline import PipelineOptions, run_pipeline

    options = PipelineOptions(skip_bertopic=skip_bertopic, only_fast=only_fast,
                              research_classical=research_classical,
                              diachronic_llm=False if no_llm else None)
    run_id = run_pipeline(get_dataset(dataset), options)
    console.print(f"[bold green]done[/] run_id={run_id}  →  {OUTPUTS_DIR / run_id}")


@cli.command("temporal")
@_DATASET
@_RUN_ID
def temporal_cmd(dataset: str, run_id: str | None) -> None:
    """Temporal analysis (connectivity, dynamic topics, trend charts) of a run."""
    from litsynth.pipeline.temporal import run_temporal

    name, rid = _resolve(dataset, run_id)
    run_temporal(rid, dataset=name)


@cli.command("diachronic")
@_DATASET
@_RUN_ID
@click.option("--no-llm", is_flag=True, help="Skip the LLM narratives.")
def diachronic_cmd(dataset: str, run_id: str | None, no_llm: bool) -> None:
    """Diachronic concept drift of the central terms of a run."""
    from litsynth.pipeline.diachronic import run_diachronic

    name, rid = _resolve(dataset, run_id)
    run_diachronic(rid, dataset=name, use_llm=False if no_llm else None)


@cli.command("index")
@_DATASET
@_RUN_ID
def index_cmd(dataset: str, run_id: str | None) -> None:
    """Per-method paper tables and the cross-method comparison table of a run."""
    from litsynth.datasets import get_dataset
    from litsynth.pipeline.paper_index import build_paper_index

    _, rid = _resolve(dataset, run_id)
    data = get_dataset(dataset).data
    build_paper_index(rid, ids_from=data if data.suffix == ".csv" else None)


# ---- bibliometrics ----------------------------------------------------------


@cli.command("bibliometrics")
@_DATASET
@click.option("--config", "config_path", type=click.Path(dir_okay=False), default=None,
              help="Bibliometric config (default: config/bibliometrics/DATASET.yaml).")
@click.option("--out", "out_dir", type=click.Path(file_okay=False), default=None,
              help="Output directory (default: data/outputs/bibliometrics/DATASET_BIBID/, "
                   "BIBID = digest of corpus and config).")
def bibliometrics_cmd(dataset: str, config_path: str | None, out_dir: str | None) -> None:
    """Bibliographic coupling, co-citation and main-path analysis of DATASET."""
    from pathlib import Path

    from litsynth.bibliometrics.pipeline import run_bibliometrics

    out = run_bibliometrics(dataset,
                            config_path=Path(config_path) if config_path else None,
                            out_dir=Path(out_dir) if out_dir else None)
    console.print(f"[bold green]done[/]  →  {out}")


# ---- runs on disk -----------------------------------------------------------


@cli.group("runs")
def runs_group() -> None:
    """Inspect runs on disk."""


@runs_group.command("list")
def runs_list() -> None:
    """List every run found under data/outputs/."""
    from litsynth.dashboard.utils.discovery import discover_runs

    registry = discover_runs(OUTPUTS_DIR)
    if registry.is_empty:
        console.print("[yellow]No runs found in data/outputs/.[/]")
        return
    table = Table(title="Runs on disk")
    for col in ("run_id", "label", "papers", "years", "tracks"):
        table.add_column(col, style="bold cyan" if col == "run_id" else None,
                         justify="right" if col == "papers" else "left")
    for r in registry.runs:
        tracks = " ".join(ico for ico, ok in [("B", r.has_bertopic), ("C", r.has_classical),
                                              ("X", r.has_cooccurrence)] if ok)
        table.add_row(r.run_id, r.label or "—",
                      f"{r.n_papers:,}" if r.n_papers is not None else "—",
                      f"{r.year_min}–{r.year_max}" if r.year_min and r.year_max else "—",
                      tracks)
    console.print(table)
    console.print("[dim]B=BERTopic · C=Classical · X=Co-occurrence[/]")


@runs_group.command("show")
@click.argument("run_id")
def runs_show(run_id: str) -> None:
    """Show the metadata of one run."""
    from litsynth.dashboard.utils.discovery import discover_runs

    info = discover_runs(OUTPUTS_DIR).by_id(run_id)
    if info is None:
        console.print(f"[red]No run with id {run_id!r}.[/]")
        sys.exit(1)
    console.print_json(json.dumps({
        "run_id": info.run_id,
        "label": info.label,
        "n_papers": info.n_papers,
        "year_min": info.year_min,
        "year_max": info.year_max,
        "tracks_present": list(info.production_tracks_available),
        "bertopic_variants": list(info.bertopic_variants),
        "cooccurrence_variants": list(info.cooccurrence_variants),
        "classical_variants": list(info.classical_variants),
    }))


# ---- Hugging Face models ----------------------------------------------------


@cli.group("models")
def models_group() -> None:
    """List or download the Hugging Face models named in config/."""


@models_group.command("list")
def models_list() -> None:
    """Show each configured model, its role and whether it is cached locally."""
    from litsynth.hf_models import configured_models, is_cached

    table = Table(title="Hugging Face models")
    for column in ("Model", "Kind", "Cached", "Used by"):
        table.add_column(column)
    for model in configured_models():
        cached = "[green]yes[/]" if is_cached(model.name) else "[red]no[/]"
        table.add_row(model.repo_id, model.kind, cached, "\n".join(model.used_by))
    console.print(table)


@models_group.command("download")
@click.argument("names", nargs=-1)
def models_download(names: tuple[str, ...]) -> None:
    """Download the configured models that are not cached yet (or only NAMES)."""
    # The one command that must be online. Reading config/rag.yaml imports litsynth.rag,
    # whose fork-safety module sets HF_HUB_OFFLINE=1 via setdefault; an explicit "0"
    # set before huggingface_hub is first imported takes precedence.
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    from litsynth.hf_models import configured_models, download, is_cached

    models = configured_models()
    if names:
        unknown = set(names) - {m.name for m in models} - {m.repo_id for m in models}
        if unknown:
            raise click.BadParameter(f"not in config: {', '.join(sorted(unknown))}")
        models = [m for m in models if m.name in names or m.repo_id in names]
    for model in models:
        if is_cached(model.name):
            console.print(f"[dim]cached[/]  {model.repo_id}")
            continue
        download(model)
        console.print(f"[green]fetched[/] {model.repo_id}")


# ---- question answering and dashboard ---------------------------------------


@cli.command("ask")
@click.argument("question")
@click.option("--dataset", default="flow", show_default=True,
              help="Dataset whose current run is queried.")
@_RUN_ID
@click.option("--year", default=None, help="Year range, e.g. 2020-2026, 2020- or -2010.")
@click.option("--topic", default=None, help="BERTopic topic ids, comma-separated.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON.")
@click.option("--no-save", is_flag=True, help="Do not log the question and answer.")
@click.option("--llm", is_flag=True,
              help="Real LLM synthesis (needs an API key); default is a free mock.")
@click.option("--bibtex", type=click.Path(dir_okay=False), default=None, metavar="PATH",
              help="Also write the retrieved papers as BibTeX.")
def ask(question: str, dataset: str, run_id: str | None, year: str | None,
        topic: str | None, as_json: bool, no_save: bool, llm: bool,
        bibtex: str | None) -> None:
    """Ask a question of the corpus (hybrid BM25 + dense retrieval, optional LLM)."""
    from litsynth.rag.ask import main as ask_main

    argv = [question, "--dataset", dataset]
    for flag, value in (("--run-id", run_id), ("--year", year), ("--topic", topic),
                        ("--bibtex", bibtex)):
        if value:
            argv += [flag, value]
    argv += [f for f, on in (("--json", as_json), ("--no-save", no_save), ("--llm", llm)) if on]
    sys.exit(ask_main(argv))


@cli.command("dashboard")
@click.option("--port", default=8501, type=int, show_default=True)
def dashboard(port: int) -> None:
    """Launch the Streamlit dashboard."""
    env = dict(os.environ)
    # macOS arm64 fork safety (torch + tokenizers + Streamlit threads): these must be in
    # the environment before Python starts, hence a child process rather than an import.
    # See litsynth/dashboard/launch.py for the full story.
    env.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.setdefault(var, "1")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env["STREAMLIT_SERVER_PORT"] = str(port)
    console.print(f"[bold]Dashboard on http://localhost:{port}/[/]  (Ctrl+C to stop)")
    sys.exit(subprocess.call([sys.executable, "-m", "litsynth.dashboard.launch"],
                             cwd=PROJECT_ROOT, env=env))


def main() -> None:
    """Entry point of the installed ``litsynth`` command."""
    cli()


if __name__ == "__main__":
    main()
