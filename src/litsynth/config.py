"""Configuration loading and validation.

All settings come exclusively from YAML files — no environment variable overrides,
no global singletons. This guarantees reproducibility: the same YAML always produces
the same settings object.

Relative paths in a study config are resolved against the repository root
(``litsynth.paths.PROJECT_ROOT``), so a command gives the same result, and the same
run_id, from any working directory.

Usage:
    from litsynth.config import get_settings, load_source_config
    settings = get_settings(Path("config/flow.yaml"))
    scopus_config = load_source_config(Path("config/sources/scopus.yaml"))
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from litsynth.paths import resolve


class PathSettings(BaseModel):
    """File system paths for data, outputs, and resources."""

    model_config = ConfigDict(extra="forbid")

    data_raw: Path
    data_processed: Path
    data_outputs: Path
    stopwords: Path
    # Whitelist of public-list words that ARE domain signal and must
    # NOT be filtered — subtracted from the public-list union both by
    # scripts/preprocessing/build_stopwords.py at generation time and by the
    # Preprocessor at load time (defence-in-depth).
    stopwords_keep: Path = Path("config/stopwords/flow/stopwords_keep.txt")
    # Concept-level stop list applied ONLY by the co-occurrence track, after
    # noun-phrase extraction (generic network hubs that are still legitimate
    # content words for the topic models). Digested into run_id.
    concept_stoplist: Path = Path("config/stopwords/flow/concept_stoplist.txt")
    # Directory of per-method hyperparameter YAMLs. Every *.yaml here is
    # digested into run_id so that changing a model parameter can never
    # silently overwrite an existing run directory.
    model_configs: Path = Path("config/models/flow")

    @field_validator("*", mode="after")
    @classmethod
    def _anchor_to_project_root(cls, value: Path) -> Path:
        """Resolve relative paths against the repository root, not the working directory.

        Before this, a script started from another directory silently read no keep-list
        (``exists()`` was False), which changed the run_id. Absolute paths pass through.
        """
        return resolve(value)


class PreprocessingSettings(BaseModel):
    """Hyperparameters for the text preprocessing pipeline."""

    model_config = ConfigDict(extra="forbid")

    min_token_length: int = 3
    max_vocab_size: int = 50000
    bigram_min_count: int = 5
    bigram_threshold: float = 10.0
    trigram_min_count: int = 3
    trigram_threshold: float = 8.0
    spacy_model: str = "en_core_sci_lg"
    spacy_fallback_models: list[str] = ["en_core_web_lg", "en_core_web_md", "en_core_web_sm"]
    batch_size: int = 64
    allowed_pos: list[str] = ["NOUN", "PROPN", "ADJ"]
    # Cut the publisher copyright/licence trailer ("© 2019 Elsevier Ltd …")
    # from abstracts before any text is used. See
    # src/litsynth/preprocessing/pipeline.py::strip_copyright_trailer. Part of run_id.
    strip_copyright_trailer: bool = True
    # Remove the section labels of structured abstracts ("Purpose:",
    # "Design/methodology/approach:", "Findings:", "Originality/value:" …)
    # that Emerald journals print inside the abstract text. The labels are
    # not content; left in, they become tokens ("originality" reached 8.7%
    # of documents on corpus v4). The text under each label is kept. See
    # src/litsynth/preprocessing/pipeline.py::strip_structured_headings. Part of run_id.
    strip_structured_headings: bool = True


def resolve_spacy_model(preprocessing: PreprocessingSettings) -> str | None:
    """The spaCy model a run will load: spacy_model if installed, else the first installed fallback.

    Returns None when no candidate is installed (the run then fails when it loads
    the model). Shared by the run_id digest and every spaCy loader, so that the
    model a run is identified by is the model it actually loads.

    "Installed" means importable as a package (how `python -m spacy download`
    installs a model) or an existing model directory, which spacy.load also
    accepts. importlib is used instead of spacy.util.is_package so that computing
    a run_id does not import spaCy.
    """
    for name in [preprocessing.spacy_model, *preprocessing.spacy_fallback_models]:
        if Path(name).is_dir():
            return name
        if name.isidentifier() and importlib.util.find_spec(name) is not None:
            return name
    return None


class ReproducibilitySettings(BaseModel):
    """Reproducibility controls: seeds and run tracking."""

    model_config = ConfigDict(extra="forbid")

    random_seed: int = 42


class Settings(BaseModel):
    """Top-level settings of one study, validated from config/<study>.yaml.

    The data source (loader and source config) is not part of a study config: it is
    a property of the corpus, declared in config/datasets.yaml.

    Pydantic v2 auto-coerces str → Path for nested Path fields.
    extra="forbid" catches typos in YAML keys immediately.
    """

    model_config = ConfigDict(extra="forbid")

    paths: PathSettings
    preprocessing: PreprocessingSettings
    reproducibility: ReproducibilitySettings


def get_settings(config_path: Path = Path("config/flow.yaml")) -> Settings:
    """Load and validate settings from a YAML file.

    Pure function: no side effects, no environment variable reads,
    no caching. Same input always produces the same output.

    Args:
        config_path: Path to the base YAML config file.

    Returns:
        Validated Settings instance.

    Raises:
        FileNotFoundError: If config_path does not exist.
        pydantic.ValidationError: If the YAML content fails schema validation.
    """
    config_path = resolve(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    return Settings.model_validate(raw)


def load_source_config(source_config_path: Path) -> dict[str, Any]:
    """Load a source-specific config (column mappings, delimiters, etc.).

    Returns the raw dict — callers (adapters) interpret the structure.

    Args:
        source_config_path: Path to a source YAML config (e.g. config/sources/wos.yaml).

    Returns:
        Raw dict of the parsed YAML.

    Raises:
        FileNotFoundError: If source_config_path does not exist.
    """
    source_config_path = resolve(source_config_path)
    if not source_config_path.exists():
        raise FileNotFoundError(f"Source config not found: {source_config_path}")
    with source_config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
