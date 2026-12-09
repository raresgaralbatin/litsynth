"""Smoke tests for the ``litsynth`` command line (no pipeline is run)."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
from click.testing import CliRunner

from litsynth import __version__
from litsynth.cli import cli


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def test_version(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0 and __version__ in result.output


def test_datasets_lists_registry(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["datasets"])
    assert result.exit_code == 0
    assert "flow" in result.output and "wilden" in result.output


@pytest.mark.parametrize("command", [
    "run", "temporal", "diachronic", "index", "bibliometrics", "ask", "dashboard",
    "runs", "models",
])
def test_every_command_has_help(runner: CliRunner, command: str) -> None:
    result = runner.invoke(cli, [command, "--help"])
    assert result.exit_code == 0, result.output


def test_unknown_dataset_is_a_usage_error(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["run", "no_such_corpus"])
    assert result.exit_code == 2           # click usage error, before any work starts


def test_models_download_rejects_unconfigured_name(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["models", "download", "gpt2"])
    assert result.exit_code == 2 and "not in config" in result.output


def test_runs_show_unknown_run(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["runs", "show", "000000000000"])
    assert "No run" in result.output


def test_models_download_is_online() -> None:
    """Listing the configs imports litsynth.rag (which defaults HF_HUB_OFFLINE=1);
    the download command must still reach the hub. Needs a fresh interpreter:
    huggingface_hub reads the variable once, when it is first imported."""
    probe = (
        "from unittest.mock import patch\n"
        "import litsynth.hf_models as hm\n"
        "from click.testing import CliRunner\n"
        "from litsynth.cli import cli\n"
        "seen = []\n"
        "def fake(m):\n"
        "    from huggingface_hub import constants\n"
        "    seen.append(constants.HF_HUB_OFFLINE)\n"
        "with patch.object(hm, 'download', fake), patch.object(hm, 'is_cached', lambda n: False):\n"
        "    CliRunner().invoke(cli, ['models', 'download', 'all-MiniLM-L6-v2'])\n"
        "print(seen)\n"
    )
    env = {k: v for k, v in os.environ.items()
           if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                         env=env, check=True).stdout
    assert out.strip() == "[False]"
