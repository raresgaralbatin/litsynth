"""Tests for WoSLoader.

Tests operate on DataFrame rows directly (_row_to_paper) — no .xls I/O needed.
Integration tests for compute_run_id use real temp files.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from litsynth.ingestion.base import Paper
from litsynth.ingestion.wos import WoSLoader


class TestRowToPaper:
    """Unit tests for _row_to_paper mapping logic."""

    def test_uid_uses_doi_when_present(self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame) -> None:
        """Row with DOI → uid should be 'doi:{doi_value}'."""
        paper = wos_loader._row_to_paper(sample_wos_df.iloc[0])
        assert paper.uid == "doi:10.1234/a"

    def test_uid_falls_back_to_wos_prefix(self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame) -> None:
        """Row without DOI → uid should be 'wos:{UT_value}'."""
        paper = wos_loader._row_to_paper(sample_wos_df.iloc[1])
        assert paper.uid == "wos:WOS:002"

    def test_year_cast_from_float(self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame) -> None:
        """Publication Year 2020.0 → year == 2020 (int)."""
        paper = wos_loader._row_to_paper(sample_wos_df.iloc[0])
        assert paper.year == 2020
        assert isinstance(paper.year, int)

    def test_citation_count_cast_from_float(self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame) -> None:
        """Times Cited 5.0 → citation_count == 5 (int)."""
        paper = wos_loader._row_to_paper(sample_wos_df.iloc[0])
        assert paper.citation_count == 5
        assert isinstance(paper.citation_count, int)

    def test_citation_count_zero(self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame) -> None:
        """Times Cited 0.0 → citation_count == 0 (not None)."""
        paper = wos_loader._row_to_paper(sample_wos_df.iloc[1])
        assert paper.citation_count == 0

    def test_authors_split_on_semicolon(self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame) -> None:
        """'Smith, J; Jones, M' → ['Smith, J', 'Jones, M']."""
        paper = wos_loader._row_to_paper(sample_wos_df.iloc[0])
        assert paper.authors == ["Smith, J", "Jones, M"]

    def test_nan_authors_returns_empty_list(self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame) -> None:
        """NaN in Authors column → authors == []."""
        paper = wos_loader._row_to_paper(sample_wos_df.iloc[2])
        assert paper.authors == []

    def test_nan_abstract_returns_none(self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame) -> None:
        """NaN in Abstract column → abstract is None."""
        paper = wos_loader._row_to_paper(sample_wos_df.iloc[1])
        assert paper.abstract is None

    def test_nan_references_returns_empty_list(self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame) -> None:
        """NaN in Cited References column → references == []."""
        paper = wos_loader._row_to_paper(sample_wos_df.iloc[2])
        assert paper.references == []

    def test_references_split_on_semicolon(self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame) -> None:
        """'Ref1; Ref2' → ['Ref1', 'Ref2']."""
        paper = wos_loader._row_to_paper(sample_wos_df.iloc[0])
        assert paper.references == ["Ref1", "Ref2"]

    def test_keywords_author_split(self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame) -> None:
        """'flow; motivation' → ['flow', 'motivation']."""
        paper = wos_loader._row_to_paper(sample_wos_df.iloc[0])
        assert paper.keywords_author == ["flow", "motivation"]

    def test_source_db_is_wos(self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame) -> None:
        """source_db should always be 'wos'."""
        paper = wos_loader._row_to_paper(sample_wos_df.iloc[0])
        assert paper.source_db == "wos"

    def test_raw_field_contains_original_values(self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame) -> None:
        """Paper.raw should preserve original column values."""
        paper = wos_loader._row_to_paper(sample_wos_df.iloc[0])
        assert paper.raw["Article Title"] == "Title One"
        assert paper.raw["DOI"] == "10.1234/a"

    def test_raw_field_has_no_nan_floats(self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame) -> None:
        """NaN values in raw dict should be replaced with None (JSON-serializable)."""
        import json
        paper = wos_loader._row_to_paper(sample_wos_df.iloc[2])
        # Should not raise
        serialized = json.dumps(paper.raw)
        assert "NaN" not in serialized

    def test_missing_ut_uses_content_hash_uid(self, wos_loader: WoSLoader) -> None:
        """Row with no DOI and no UT should use a stable wos:hash_... uid."""
        row = pd.Series(
            {
                "UT (Unique WOS ID)": None,
                "Article Title": "Some Title",
                "Abstract": "Some abstract.",
                "Publication Year": 2020.0,
                "Authors": "Smith, J",
                "Author Keywords": "flow",
                "Keywords Plus": None,
                "DOI": None,
                "Cited References": None,
                "Times Cited, WoS Core": 1.0,
                "Research Areas": None,
            }
        )
        paper = wos_loader._row_to_paper(row)
        assert paper.uid.startswith("wos:hash_")
        assert len(paper.uid) == len("wos:hash_") + 12

    def test_content_hash_uid_is_deterministic(self, wos_loader: WoSLoader) -> None:
        """Same content always produces the same content-hash uid."""
        row = pd.Series(
            {
                "UT (Unique WOS ID)": None,
                "Article Title": "Stable Title",
                "Abstract": "Abstract.",
                "Publication Year": 2021.0,
                "Authors": "Jones, A",
                "Author Keywords": None,
                "Keywords Plus": None,
                "DOI": None,
                "Cited References": None,
                "Times Cited, WoS Core": 0.0,
                "Research Areas": None,
            }
        )
        p1 = wos_loader._row_to_paper(row)
        p2 = wos_loader._row_to_paper(row)
        assert p1.uid == p2.uid

    def test_load_all_rows_when_ut_column_empty(
        self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame
    ) -> None:
        """load() should handle all rows even when UT column is entirely empty."""
        df_no_ut = sample_wos_df.copy()
        df_no_ut["UT (Unique WOS ID)"] = None  # simulate empty UT column

        original_load = wos_loader._load_dataframe
        wos_loader._load_dataframe = lambda path: df_no_ut  # type: ignore[method-assign]
        try:
            papers = wos_loader.load(Path("dummy.xls"))
        finally:
            wos_loader._load_dataframe = original_load  # type: ignore[method-assign]

        # All 3 rows should be loaded (rows 0 and 2 use DOI, row 1 uses hash)
        assert len(papers) == 3
        uids = {p.uid for p in papers}
        assert "doi:10.1234/a" in uids
        assert "doi:10.1234/c" in uids
        # row 1 has no DOI and no UT → content hash
        assert any(uid.startswith("wos:hash_") for uid in uids)

    def test_result_is_paper_instance(self, wos_loader: WoSLoader, sample_wos_df: pd.DataFrame) -> None:
        """_row_to_paper should return a Paper instance."""
        paper = wos_loader._row_to_paper(sample_wos_df.iloc[0])
        assert isinstance(paper, Paper)


class TestComputeRunId:
    """Tests for the run_id computation."""

    def test_run_id_is_12_chars(self, wos_loader: WoSLoader, tmp_path: Path) -> None:
        """run_id should be exactly 12 hex characters."""
        data_file = tmp_path / "data.xls"
        config_file = tmp_path / "wos.yaml"
        data_file.write_bytes(b"fake xls content")
        config_file.write_bytes(b"columns: {}")
        run_id = wos_loader.compute_run_id(data_file, config_file)
        assert len(run_id) == 12
        assert all(c in "0123456789abcdef" for c in run_id)

    def test_run_id_is_deterministic(self, wos_loader: WoSLoader, tmp_path: Path) -> None:
        """Same inputs always produce the same run_id."""
        data_file = tmp_path / "data.xls"
        config_file = tmp_path / "wos.yaml"
        data_file.write_bytes(b"some content")
        config_file.write_bytes(b"source_db: wos")
        id1 = wos_loader.compute_run_id(data_file, config_file)
        id2 = wos_loader.compute_run_id(data_file, config_file)
        assert id1 == id2

    def test_run_id_changes_with_different_data(self, wos_loader: WoSLoader, tmp_path: Path) -> None:
        """Different file content produces different run_id."""
        config_file = tmp_path / "wos.yaml"
        config_file.write_bytes(b"source_db: wos")

        file_a = tmp_path / "a.xls"
        file_b = tmp_path / "b.xls"
        file_a.write_bytes(b"content A")
        file_b.write_bytes(b"content B")

        assert wos_loader.compute_run_id(file_a, config_file) != wos_loader.compute_run_id(file_b, config_file)

    def test_run_id_changes_with_different_config(self, wos_loader: WoSLoader, tmp_path: Path) -> None:
        """Different config content produces different run_id."""
        data_file = tmp_path / "data.xls"
        data_file.write_bytes(b"same content")

        config_a = tmp_path / "a.yaml"
        config_b = tmp_path / "b.yaml"
        config_a.write_bytes(b"source_db: wos")
        config_b.write_bytes(b"source_db: scopus")

        assert wos_loader.compute_run_id(data_file, config_a) != wos_loader.compute_run_id(data_file, config_b)

    def test_run_id_matches_expected_hash(
        self, wos_loader: WoSLoader, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """run_id mirrors DataLoader._digest_run_inputs exactly.

        Updated 2026-06-19: both stopword files are digested.
        Updated 2026-09-03: the concept stop list, the validated
        preprocessing settings (canonical JSON) and every
        config/models/*.yaml (canonical JSON) are digested too, so that a
        model-parameter change can never overwrite an existing run
        directory. This test spells the contract out in full on purpose.
        Updated 2026-12-10: seed 42 with the configured spaCy model installed
        (the setup of the reported runs) adds nothing; see TestRunIdSeedAndModel.
        """
        import json

        import yaml

        # Pin "configured model installed" so the result does not depend on
        # which spaCy models this machine has.
        monkeypatch.setattr(
            "litsynth.ingestion.base.resolve_spacy_model", lambda prep: prep.spacy_model
        )

        data_file = tmp_path / "data.xls"
        config_file = tmp_path / "wos.yaml"
        data_bytes = b"test data"
        config_bytes = b"test config"
        data_file.write_bytes(data_bytes)
        config_file.write_bytes(config_bytes)

        paths = wos_loader.settings.paths
        parts = [config_bytes, data_bytes]
        parts.append(paths.stopwords.read_bytes())
        parts.append(paths.stopwords_keep.read_bytes() if paths.stopwords_keep.exists() else b"")
        parts.append(paths.concept_stoplist.read_bytes() if paths.concept_stoplist.exists() else b"")
        parts.append(
            wos_loader.settings.preprocessing.model_dump_json(exclude_none=True).encode("utf-8")
        )
        if paths.model_configs.is_dir():
            for yml in sorted(paths.model_configs.glob("*.yaml")):
                data = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
                parts.append(yml.name.encode("utf-8"))
                parts.append(
                    json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
                )
        expected = hashlib.sha256(b"".join(parts)).hexdigest()[:12]
        assert wos_loader.compute_run_id(data_file, config_file) == expected

    def test_run_id_changes_with_model_config(self, wos_loader: WoSLoader, tmp_path: Path, monkeypatch) -> None:
        """A changed value in any config/models/*.yaml must change run_id
        (2026-09-03: previously it did not, so re-running with a different
        clustering parameter overwrote the previous run directory)."""
        data_file = tmp_path / "data.xls"
        config_file = tmp_path / "wos.yaml"
        data_file.write_bytes(b"d")
        config_file.write_bytes(b"c")

        mdir = tmp_path / "models"
        mdir.mkdir()
        (mdir / "bertopic.yaml").write_text("hdbscan:\n  min_cluster_size: 15\n", encoding="utf-8")
        monkeypatch.setattr(wos_loader.settings.paths, "model_configs", mdir)
        rid_a = wos_loader.compute_run_id(data_file, config_file)

        (mdir / "bertopic.yaml").write_text("hdbscan:\n  min_cluster_size: 20\n", encoding="utf-8")
        rid_b = wos_loader.compute_run_id(data_file, config_file)
        assert rid_a != rid_b

        # a comment-only edit must NOT change the id (canonical JSON of the values)
        (mdir / "bertopic.yaml").write_text("# comment\nhdbscan:\n  min_cluster_size: 20\n", encoding="utf-8")
        assert wos_loader.compute_run_id(data_file, config_file) == rid_b


class TestRunIdSeedAndModel:
    """The seed and a spaCy fallback enter run_id only when they differ from the
    setup of the reported runs (seed 42, configured model installed), so the
    reported identifiers stay valid (2026-12-10)."""

    @pytest.fixture
    def files(self, tmp_path: Path) -> tuple[Path, Path]:
        """A data file and a source config to hash."""
        data_file = tmp_path / "data.xls"
        config_file = tmp_path / "wos.yaml"
        data_file.write_bytes(b"d")
        config_file.write_bytes(b"c")
        return data_file, config_file

    @pytest.fixture
    def configured_model_installed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Pretend spacy_model is installed, whatever this machine has."""
        monkeypatch.setattr(
            "litsynth.ingestion.base.resolve_spacy_model", lambda prep: prep.spacy_model
        )

    @pytest.mark.usefixtures("configured_model_installed")
    def test_seed_42_adds_nothing(
        self, wos_loader: WoSLoader, files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Seed 42 hashes exactly like a digest without a seed part."""
        rid_42 = wos_loader.compute_run_id(*files)
        monkeypatch.setattr("litsynth.ingestion.base._REPORTED_RUNS_SEED", 7)
        monkeypatch.setattr(wos_loader.settings.reproducibility, "random_seed", 7)
        # With the baseline moved to 7, seed 7 must hash like seed 42 did.
        assert wos_loader.compute_run_id(*files) == rid_42

    @pytest.mark.usefixtures("configured_model_installed")
    def test_other_seed_changes_run_id(
        self, wos_loader: WoSLoader, files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A different seed gets its own run directory."""
        rid_42 = wos_loader.compute_run_id(*files)
        monkeypatch.setattr(wos_loader.settings.reproducibility, "random_seed", 7)
        rid_7 = wos_loader.compute_run_id(*files)
        monkeypatch.setattr(wos_loader.settings.reproducibility, "random_seed", 8)
        assert len({rid_42, rid_7, wos_loader.compute_run_id(*files)}) == 3

    def test_spacy_fallback_changes_run_id(
        self, wos_loader: WoSLoader, files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A run that would load a fallback model is a different run."""
        target = "litsynth.ingestion.base.resolve_spacy_model"
        monkeypatch.setattr(target, lambda prep: prep.spacy_model)
        rid_configured = wos_loader.compute_run_id(*files)
        monkeypatch.setattr(target, lambda prep: prep.spacy_fallback_models[0])
        rid_fallback = wos_loader.compute_run_id(*files)
        monkeypatch.setattr(target, lambda prep: None)
        rid_none = wos_loader.compute_run_id(*files)
        assert rid_fallback != rid_configured
        # No model installed: nothing to record, the run fails when it loads one.
        assert rid_none == rid_configured


class TestResolveSpacyModel:
    """litsynth.config.resolve_spacy_model picks the first installed candidate."""

    def test_order_and_none(self, wos_loader: WoSLoader, monkeypatch: pytest.MonkeyPatch) -> None:
        """Configured model first, then fallbacks in order; None when nothing is installed."""
        import importlib.util

        from litsynth.config import resolve_spacy_model

        prep = wos_loader.settings.preprocessing
        installed: set[str] = set()
        monkeypatch.setattr(
            importlib.util, "find_spec", lambda name: object() if name in installed else None
        )
        assert resolve_spacy_model(prep) is None
        installed.update(prep.spacy_fallback_models[1:])
        assert resolve_spacy_model(prep) == prep.spacy_fallback_models[1]
        installed.add(prep.spacy_model)
        assert resolve_spacy_model(prep) == prep.spacy_model

    def test_model_directory(self, wos_loader: WoSLoader, tmp_path: Path, monkeypatch) -> None:
        """A model directory counts as installed, as spacy.load accepts one."""
        from litsynth.config import resolve_spacy_model

        prep = wos_loader.settings.preprocessing
        monkeypatch.setattr(prep, "spacy_model", str(tmp_path))
        assert resolve_spacy_model(prep) == str(tmp_path)
