"""Canonical schema and abstract base classes for data ingestion.

The Paper Pydantic model is the single contract between ingestion and all
downstream analysis modules. Every adapter maps to it; every module reads from it.

The ProcessedCorpus dataclass is the output of the preprocessing pipeline.
It is an internal intermediate result — a plain dataclass (no Pydantic validation
overhead) because it is produced and consumed within our own code.

Persistence layout for ProcessedCorpus (run_id is sha256[:12]):
  data/processed/papers_{run_id}.parquet   — flat paper table, list fields as pa.list_(string)
  data/processed/tokenized_{run_id}.json   — {uid: [token, ...]}
  data/processed/meta_{run_id}.json        — {run_id, vocab, paper_count, created_at, ...}
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from litsynth.config import resolve_spacy_model
from litsynth.hf_models import hub_repo_id, revision_for
from litsynth.methods import METHODS_VERSION

if TYPE_CHECKING:
    from litsynth.config import Settings

# The seed of every reported run. A run with this seed hashes without a seed part,
# so the published run identifiers stay valid (see DataLoader._digest_run_inputs).
# A fixed constant on purpose: changing the default of ReproducibilitySettings
# must not change what an existing identifier means.
_REPORTED_RUNS_SEED = 42

# The BERTopic embedding model and hub commit of every reported run (pinned in
# config/hf_models.yaml on 2026-12-10; the commit dates from 2025-03-06, before the
# runs). Fixed here for the same reason as the seed: a later change of the pin must
# change the run id, while the reported identifiers keep their meaning.
_REPORTED_RUNS_EMBEDDING = (
    "sentence-transformers/allenai-specter",
    "2c68eeca61259b2dd70c3f2628219f925df7031a",
)

# ---------------------------------------------------------------------------
# Canonical Paper schema
# ---------------------------------------------------------------------------

PAPERS_SCHEMA = pa.schema(
    [
        pa.field("uid", pa.string()),
        pa.field("title", pa.string()),
        pa.field("abstract", pa.string()),
        pa.field("year", pa.int32()),
        pa.field("authors", pa.list_(pa.string())),
        pa.field("keywords_author", pa.list_(pa.string())),
        pa.field("keywords_index", pa.list_(pa.string())),
        pa.field("doi", pa.string()),
        pa.field("references", pa.list_(pa.string())),
        pa.field("citation_count", pa.int32()),
        pa.field("research_areas", pa.list_(pa.string())),
        pa.field("source_db", pa.string()),
        pa.field("raw", pa.string()),  # JSON-serialized original row
    ]
)


class Paper(BaseModel):
    """Canonical representation of a single academic paper.

    frozen=True: hashable, immutable after construction — prevents accidental
    mutation in downstream analysis code.
    extra="forbid": typos in field names raise immediately at construction time.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    uid: str
    title: str | None = None
    abstract: str | None = None
    year: int | None = None
    authors: list[str] = []
    keywords_author: list[str] = []
    keywords_index: list[str] = []
    doi: str | None = None
    references: list[str] = []
    citation_count: int | None = None
    research_areas: list[str] = []
    source_db: str
    raw: dict = {}

    @field_validator("uid")
    @classmethod
    def uid_must_be_nonempty(cls, v: str) -> str:
        """uid is the primary key — must not be blank."""
        if not v.strip():
            raise ValueError("uid must not be empty or whitespace")
        return v.strip()


# ---------------------------------------------------------------------------
# ProcessedCorpus: internal intermediate result
# ---------------------------------------------------------------------------


@dataclass
class ProcessedCorpus:
    """Output of the preprocessing pipeline.

    Uses a plain dataclass (not Pydantic) — no validation overhead needed for
    internal intermediate results produced and consumed by our own code.
    """

    run_id: str
    papers: list[Paper]
    tokenized_docs: dict[str, list[str]]  # uid → token list
    vocab: list[str]  # sorted vocabulary (deduplicated, frequency-filtered)
    config_path: Path
    input_path: Path
    created_at: str  # ISO 8601 timestamp (UTC)
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(self, processed_dir: Path) -> None:
        """Persist this corpus to three files under processed_dir.

        Files written:
          papers_{run_id}.parquet
          tokenized_{run_id}.json
          meta_{run_id}.json
        """
        processed_dir.mkdir(parents=True, exist_ok=True)
        self._save_papers(processed_dir / f"papers_{self.run_id}.parquet")
        self._save_tokenized(processed_dir / f"tokenized_{self.run_id}.json")
        self._save_meta(processed_dir / f"meta_{self.run_id}.json")

    def _save_papers(self, path: Path) -> None:
        rows = []
        for p in self.papers:
            rows.append(
                {
                    "uid": p.uid,
                    "title": p.title,
                    "abstract": p.abstract,
                    "year": p.year,
                    "authors": p.authors,
                    "keywords_author": p.keywords_author,
                    "keywords_index": p.keywords_index,
                    "doi": p.doi,
                    "references": p.references,
                    "citation_count": p.citation_count,
                    "research_areas": p.research_areas,
                    "source_db": p.source_db,
                    "raw": json.dumps(p.raw, default=str),
                }
            )
        table = pa.Table.from_pylist(rows, schema=PAPERS_SCHEMA)
        pq.write_table(table, path, compression="snappy")

    def _save_tokenized(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.tokenized_docs, ensure_ascii=False, indent=None),
            encoding="utf-8",
        )

    def _save_meta(self, path: Path) -> None:
        meta = {
            "run_id": self.run_id,
            "vocab": self.vocab,
            "paper_count": len(self.papers),
            "token_count": sum(len(toks) for toks in self.tokenized_docs.values()),
            "created_at": self.created_at,
            "config_path": str(self.config_path),
            "input_path": str(self.input_path),
            **self.metadata,
        }
        path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, run_id: str, processed_dir: Path) -> ProcessedCorpus:
        """Load a previously saved ProcessedCorpus from disk.

        Raises:
            FileNotFoundError: If any of the three expected files are missing.
        """
        parquet_path = processed_dir / f"papers_{run_id}.parquet"
        tokens_path = processed_dir / f"tokenized_{run_id}.json"
        meta_path = processed_dir / f"meta_{run_id}.json"

        for p in (parquet_path, tokens_path, meta_path):
            if not p.exists():
                raise FileNotFoundError(f"Cache file missing: {p}")

        papers = cls._load_papers(parquet_path)
        tokenized_docs = json.loads(tokens_path.read_text(encoding="utf-8"))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        vocab = meta.pop("vocab")
        paper_count = meta.pop("paper_count")
        token_count = meta.pop("token_count")
        created_at = meta.pop("created_at")
        config_path = Path(meta.pop("config_path"))
        input_path = Path(meta.pop("input_path"))

        # Cache-integrity checks: raise (don't assert) so that running under
        # `python -O` does not silently swallow a corrupted cache. The cache
        # is three flat files keyed by run_id (see save() above), not a
        # subdirectory — the remediation message names them explicitly.
        cache_files = (
            f"data/processed/papers_{run_id}.parquet, "
            f"data/processed/tokenized_{run_id}.json, "
            f"data/processed/meta_{run_id}.json"
        )
        if len(papers) != paper_count:
            raise ValueError(
                f"ProcessedCorpus cache integrity error: papers_{run_id}.parquet "
                f"has {len(papers)} rows but meta_{run_id}.json claims "
                f"{paper_count}. Delete {cache_files} and re-run preprocessing."
            )
        actual_tokens = sum(len(t) for t in tokenized_docs.values())
        if actual_tokens != token_count:
            raise ValueError(
                f"ProcessedCorpus cache integrity error: tokenized_{run_id}.json "
                f"has {actual_tokens} tokens but meta_{run_id}.json claims "
                f"{token_count}. Delete {cache_files} and re-run preprocessing."
            )

        return cls(
            run_id=run_id,
            papers=papers,
            tokenized_docs=tokenized_docs,
            vocab=vocab,
            config_path=config_path,
            input_path=input_path,
            created_at=created_at,
            metadata=meta,
        )

    @staticmethod
    def _load_papers(path: Path) -> list[Paper]:
        table = pq.read_table(path)
        papers = []
        for row in table.to_pylist():
            row["raw"] = json.loads(row["raw"]) if row.get("raw") else {}
            # Convert None list fields back to empty lists
            for list_field in ("authors", "keywords_author", "keywords_index", "references", "research_areas"):
                if row.get(list_field) is None:
                    row[list_field] = []
            papers.append(Paper.model_validate(row))
        return papers

    @staticmethod
    def cache_exists(run_id: str, processed_dir: Path) -> bool:
        """Return True only if all three cache files exist for this run_id."""
        return all(
            (processed_dir / f"{stem}_{run_id}.{ext}").exists()
            for stem, ext in [("papers", "parquet"), ("tokenized", "json"), ("meta", "json")]
        )


# ---------------------------------------------------------------------------
# Abstract DataLoader base class
# ---------------------------------------------------------------------------


class DataLoader(ABC):
    """Abstract base class for all data source adapters.

    Each new data source = one new subclass in litsynth/ingestion/.
    Nothing downstream changes.
    """

    def __init__(self, source_config: dict[str, Any], settings: Settings) -> None:
        """Inject source config and global settings."""
        self.source_config = source_config
        self.settings = settings

    @abstractmethod
    def load(self, path: Path) -> list[Paper]:
        """Load all papers from path.

        Raises ValueError on unrecoverable errors (e.g. missing required fields
        for every row). Logs and skips on per-row optional field failures.
        """
        ...

    @abstractmethod
    def compute_run_id(self, path: Path, config_path: Path) -> str:
        """Compute a reproducible 12-char run identifier.

        Subclasses read the source file bytes (a single file, or a sorted
        directory walk for chunked exports) and delegate to
        ``_digest_run_inputs`` so every adapter shares ONE digest contract.
        """
        ...

    def _digest_run_inputs(self, config_path: Path, file_bytes: bytes) -> str:
        """Shared run_id digest — the single definition of "what identifies a run".

        run_id = sha256( source_config_bytes
                       ‖ source_file_bytes
                       ‖ stopwords.txt ‖ stopwords_keep.txt ‖ concept_stoplist.txt
                       ‖ canonical-JSON(preprocessing settings)
                       ‖ for each config/models/*.yaml (sorted): name ‖ canonical-JSON(content)
                       )[:12]

        Why each part is included:
          - source config + data file: the corpus definition (original contract).
          - the three stop-word files: editing them must invalidate the cached
            ProcessedCorpus (added 2026-06-19 / 2026-09-03).
          - preprocessing settings: the spaCy model, POS filter and phrase
            thresholds determine the token stream; hashed as canonical JSON
            of the validated model so a comment edit in base.yaml does NOT
            churn the id but a value change does.
          - model configs: previously NOT hashed, so changing e.g.
            min_cluster_size wrote into the SAME output directory and
            overwrote the previous run (added 2026-09-03). Hashed as
            canonical JSON for the same reason as above.

        Two further parts are appended ONLY when they differ from the setup of
        the reported runs, so those runs keep their identifiers (added 2026-12-10):
          - "random_seed=N" when reproducibility.random_seed != 42. The seed
            drives UMAP (BERTopic), the NMF/LDA/LSA random_state (classical) and
            Leiden (co-occurrence); before this, a run with another seed wrote
            into the run directory of the seed-42 run.
          - "spacy_model=NAME" when the configured spacy_model is not
            installed and a fallback from spacy_fallback_models would be
            loaded instead (see litsynth.config.resolve_spacy_model). The
            token stream depends on the model, so a fallback run must not
            reuse the cache of a run made with the configured model. When no
            candidate is installed nothing is appended; the run then fails
            when it loads the model.

        Two more follow the same rule (added 2026-12-10, methods review S0):
          - "methods_version=N" when litsynth.methods.METHODS_VERSION != 0, i.e.
            once a review decision has changed a method's code (not its config).
          - "embedding_revision=SHA" when the BERTopic embedding model is pinned
            (config/hf_models.yaml) to another model or commit than the reported
            runs used. The model name itself is already in bertopic.yaml; the
            revision records which weights were loaded. An unpinned model adds
            nothing (tests/test_hf_models.py requires a pin for every configured
            model). The pins file is looked up two levels above the model-config
            directory (config/models/<study> -> config/).

        Every parameter of Tracks A to C lives in the model YAMLs (the in-code
        per-dataset BERTopic override of the early runs was removed). Known to be
        missing from the digest: the settings of the temporal and diachronic
        stages, the flow stop list that BERTopic applies to every corpus, the
        library versions, and any code change without a new METHODS_VERSION
        (docs/methods-review/stages/S0.md, O2, O3 and O8; stage S1 redesigns the id).
        """
        paths = self.settings.paths
        parts: list[bytes] = [config_path.read_bytes(), file_bytes]

        parts.append(paths.stopwords.read_bytes())
        parts.append(paths.stopwords_keep.read_bytes() if paths.stopwords_keep.exists() else b"")
        parts.append(paths.concept_stoplist.read_bytes() if paths.concept_stoplist.exists() else b"")

        parts.append(
            self.settings.preprocessing.model_dump_json(exclude_none=True).encode("utf-8")
        )

        model_dir = paths.model_configs
        embedding_model: str | None = None
        if model_dir.is_dir():
            for yml in sorted(model_dir.glob("*.yaml")):
                with yml.open("r", encoding="utf-8") as fh:
                    data = yaml.safe_load(fh) or {}
                if yml.name == "bertopic.yaml":
                    embedding_model = (data.get("embeddings") or {}).get("model_name")
                parts.append(yml.name.encode("utf-8"))
                parts.append(
                    json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
                    .encode("utf-8")
                )

        parts += self._parts_differing_from_reported_runs(embedding_model, model_dir)
        return hashlib.sha256(b"".join(parts)).hexdigest()[:12]

    def _parts_differing_from_reported_runs(
        self, embedding_model: str | None, model_dir: Path
    ) -> list[bytes]:
        """Digest parts that exist only when a setting differs from the reported runs.

        See ``_digest_run_inputs`` for why each part exists. Returns them in a fixed
        order (seed, spaCy fallback, methods version, embedding revision), so a run
        that differs in several ways still has one well-defined identifier.
        """
        extra: list[bytes] = []
        seed = self.settings.reproducibility.random_seed
        if seed != _REPORTED_RUNS_SEED:
            extra.append(f"random_seed={seed}".encode())

        prep = self.settings.preprocessing
        loaded_model = resolve_spacy_model(prep)
        if loaded_model is not None and loaded_model != prep.spacy_model:
            extra.append(f"spacy_model={loaded_model}".encode())

        if METHODS_VERSION != 0:
            extra.append(f"methods_version={METHODS_VERSION}".encode())

        revision = (
            revision_for(embedding_model, config_dir=model_dir.parent.parent)
            if embedding_model else None
        )
        if revision is not None and (
            (hub_repo_id(embedding_model or ""), revision) != _REPORTED_RUNS_EMBEDDING
        ):
            extra.append(f"embedding_revision={revision}".encode())
        return extra

    @abstractmethod
    def iter_papers(self, path: Path) -> Iterator[Paper]:
        """Yield papers one at a time (memory-efficient alternative to load)."""
        ...
