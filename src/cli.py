"""Unified CLI — single entry point that wraps everything in scripts/.

Replaces the scattered `python scripts/run_pipeline.py …`,
`python -m src.rag.ask …`, etc. invocations with a coherent
`research-synthesis` command surface.

Subcommands:
  research-synthesis pipeline run --dataset NAME [--skip-bertopic] [--only-fast]
  research-synthesis pipeline list-datasets
  research-synthesis ask "QUESTION" [--year RANGE] [--topic IDS] [--json] [--llm]
  research-synthesis runs list
  research-synthesis runs show RUN_ID
  research-synthesis dashboard          # launch Streamlit Q&A page

Run `research-synthesis --help` for full reference. Each subcommand has
its own --help with the relevant flags.
"""

from __future__ import annotations

import json as _json
import os
import subprocess
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
console = Console()


# ---- root group -------------------------------------------------------------


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(version="0.1.0", prog_name="research-synthesis")
def cli() -> None:
    """Computational research-synthesis pipeline — unified CLI.

    Subcommands cover pipeline runs, RAG question answering, run
    inspection, and launching the Streamlit Q&A page. Use
    `research-synthesis <subcommand> --help` for details on any one.
    """


# ---- pipeline ---------------------------------------------------------------


@cli.group(help="Run, inspect, and manage pipeline runs.")
def pipeline() -> None:
    pass


@pipeline.command("run", help="Run the full pipeline on a dataset.")
@click.option("--dataset", "-d", required=True,
              help="Dataset preset key (see `list-datasets`).")
@click.option("--skip-bertopic", is_flag=True, help="Skip the BERTopic track.")
@click.option("--only-fast", is_flag=True,
              help="Run only the fast tracks (cooc + classical).")
def pipeline_run(dataset: str, skip_bertopic: bool, only_fast: bool) -> None:
    """Run the pipeline by invoking scripts/run_pipeline.py."""
    cmd = [sys.executable, "scripts/run_pipeline.py", "--dataset", dataset]
    if skip_bertopic:
        cmd.append("--skip-bertopic")
    if only_fast:
        cmd.append("--only-fast")
    console.print(f"[bold]Running:[/] {' '.join(cmd)}")
    sys.exit(subprocess.call(cmd, cwd=PROJECT_ROOT))


@pipeline.command("list-datasets", help="List dataset preset keys.")
def pipeline_list_datasets() -> None:
    from scripts._common import DATASET_PRESETS

    table = Table(title="Available datasets")
    table.add_column("Key", style="bold cyan")
    table.add_column("Source")
    for key, preset in sorted(DATASET_PRESETS.items()):
        source = str(preset[1]) if len(preset) >= 2 else "—"
        table.add_row(key, source)
    console.print(table)


# ---- ask --------------------------------------------------------------------


@cli.command("ask", help="Ask a question of the corpus (RAG).")
@click.argument("question")
@click.option("--year", default=None,
              help="Year range filter, e.g. 2020-2026 or 2020- or -2010.")
@click.option("--topic", default=None,
              help="BERTopic topic IDs to restrict to, comma-separated.")
@click.option("--run-id", default=None,
              help="Override the default run (auto-selected from disk).")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of formatted text.")
@click.option("--no-save", is_flag=True, help="Do not log the Q+A to rag_log/.")
@click.option("--llm", is_flag=True,
              help="Use real LLM synthesis (requires ANTHROPIC_API_KEY). "
                   "Without this flag, falls back to mock — fast, zero cost.")
@click.option("--bibtex", type=click.Path(dir_okay=False, path_type=str), default=None,
              metavar="PATH",
              help="Also write retrieved papers as a BibTeX file at PATH "
                   "(Zotero/Mendeley-compatible).")
def ask(question: str, year: str | None, topic: str | None,
        run_id: str | None, as_json: bool, no_save: bool, llm: bool,
        bibtex: str | None) -> None:
    """Forward to src.rag.ask which already has a robust argparse interface.

    `--llm` is implemented by setting RAG_USE_LLM=1 in the subprocess
    environment. The synthesizer reads that env var and overrides
    `synthesis.mock=true` from config.
    """
    cmd = [sys.executable, "-m", "src.rag.ask", question]
    if year:
        cmd += ["--year", year]
    if topic:
        cmd += ["--topic", topic]
    if run_id:
        cmd += ["--run-id", run_id]
    if as_json:
        cmd.append("--json")
    if no_save:
        cmd.append("--no-save")
    if bibtex:
        cmd += ["--bibtex", bibtex]

    env = os.environ.copy()
    if llm:
        env["RAG_USE_LLM"] = "1"

    sys.exit(subprocess.call(cmd, cwd=PROJECT_ROOT, env=env))


# ---- runs -------------------------------------------------------------------


@cli.group("runs", help="Inspect runs on disk.")
def runs_group() -> None:
    pass


@runs_group.command("list", help="List every run discovered on disk.")
def runs_list() -> None:
    from src.dashboard.utils.discovery import discover_runs

    registry = discover_runs(PROJECT_ROOT / "data" / "outputs")
    if registry.is_empty:
        console.print("[yellow]No runs found in data/outputs/.[/]")
        return

    table = Table(title="Runs on disk")
    table.add_column("run_id", style="bold cyan")
    table.add_column("Label")
    table.add_column("Papers", justify="right")
    table.add_column("Years")
    table.add_column("Tracks")

    for r in registry.runs:
        tracks = " ".join(
            ico for ico, ok in [
                ("B", r.has_bertopic), ("C", r.has_classical),
                ("X", r.has_cooccurrence),
            ] if ok
        )
        table.add_row(
            r.run_id, r.label or "—",
            f"{r.n_papers:,}" if r.n_papers is not None else "—",
            f"{r.year_min}–{r.year_max}" if r.year_min and r.year_max else "—",
            tracks,
        )
    console.print(table)
    console.print(
        "[dim]B=BERTopic · C=Classical · X=Cooccurrence · ∼=Consensus · Δ=Drift[/]"
    )


@runs_group.command("show", help="Show detailed metadata for a single run.")
@click.argument("run_id")
def runs_show(run_id: str) -> None:
    from src.dashboard.utils.discovery import discover_runs

    info = discover_runs(PROJECT_ROOT / "data" / "outputs").by_id(run_id)
    if info is None:
        console.print(f"[red]No run with id {run_id!r}.[/]")
        sys.exit(1)
    payload = {
        "run_id": info.run_id,
        "label": info.label,
        "n_papers": info.n_papers,
        "year_min": info.year_min,
        "year_max": info.year_max,
        "tracks_present": list(info.production_tracks_available),
        "bertopic_variants": list(info.bertopic_variants),
        "cooccurrence_variants": list(info.cooccurrence_variants),
        "classical_variants": list(info.classical_variants),
    }
    console.print_json(_json.dumps(payload))


# ---- launchers --------------------------------------------------------------


@cli.command("dashboard", help="Launch the Streamlit dashboard.")
@click.option("--port", default=8501, type=int, show_default=True)
@click.option("--headless", is_flag=True, help="Don't auto-open the browser.")
def dashboard(port: int, headless: bool) -> None:
    cmd = [
        sys.executable, "-m", "streamlit", "run",
        "src/dashboard/app.py",
        "--server.port", str(port),
        # CRITICAL: disable the file watcher. Streamlit's default watcher uses
        # a thread that forks subprocesses, which collides with PyTorch +
        # tokenizers on macOS arm64 (EXC_BAD_ACCESS in
        # _pthread_atfork_child_handlers — "crashed on child side of fork
        # pre-exec"). The fileWatcherType=none flag disables hot-reload, which
        # we don't need for a demo anyway. Combined with the env vars below
        # this completely eliminates the fork-safety crash.
        "--server.fileWatcherType", "none",
        # Single-process mode further reduces the surface area.
        "--server.runOnSave", "false",
    ]
    if headless:
        cmd += ["--server.headless", "true"]

    env = dict(os.environ)
    # macOS fork-safety defense-in-depth — these belong here even with the
    # watcher off, because torch/sentence-transformers can still trigger a
    # fork-after-CoreFoundation-init on first model load.
    env.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Cap thread pools — Streamlit + torch + numpy each spawn worker threads;
    # under fork they pile up. 4 threads is plenty for a 1-user demo.
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")

    console.print(f"[bold]Launching dashboard on http://localhost:{port}/[/]")
    console.print(
        "[dim]File watcher disabled (no hot-reload). To pick up code changes, "
        "stop the server (Ctrl+C) and re-launch.[/]"
    )
    sys.exit(subprocess.call(cmd, cwd=PROJECT_ROOT, env=env))


# The `api` (FastAPI REST) and `mcp` (Claude Desktop integration)
# subcommands were removed on 2026-06-20. The supervisor-facing tool
# exposes the RAG through three surfaces only: CLI (`ask`), Jupyter
# widget (`from src.rag.widget import RagWidget`), and Streamlit Q&A
# (`research-synthesis dashboard`). Git history preserves the previous
# implementations of src/api/ and src/mcp_server/ for future revival.


# ---- module entry point -----------------------------------------------------


def main() -> None:
    """`python -m src.cli` or installed `research-synthesis` command."""
    cli()


if __name__ == "__main__":
    main()
