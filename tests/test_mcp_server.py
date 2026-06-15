"""Tests for src/mcp_server/server.py.

Verifies the MCP server initializes and exposes the expected tools with
the expected schemas. Does not exercise the actual RAG retriever (would
load SPECTER); the query_corpus tool is tested via the same patches used
in tests/api/test_app.py.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.mcp_server.server import (
    get_run_info,
    list_runs,
    mcp,
    query_corpus,
)


class TestServerInit:
    def test_server_has_name(self) -> None:
        assert mcp.name == "research-synthesis"

    def test_tools_registered(self) -> None:
        tools = mcp._tool_manager.list_tools()
        names = {t.name for t in tools}
        assert {"query_corpus", "list_runs", "get_run_info"} <= names

    def test_tools_have_docstrings(self) -> None:
        for tool in mcp._tool_manager.list_tools():
            assert tool.description
            assert len(tool.description) > 30


class TestListRuns:
    def test_list_runs_returns_list(self) -> None:
        result = list_runs()
        assert isinstance(result, list)
        # The actual project has multiple runs; just verify shape.
        if result:
            assert "run_id" in result[0]
            assert "n_papers" in result[0]
            assert "has_consensus" in result[0]


class TestGetRunInfo:
    def test_get_run_info_returns_error_for_missing_id(self) -> None:
        result = get_run_info("nonexistent_run_id_xyz")
        assert "error" in result

    def test_get_run_info_returns_shape_for_real_run(self) -> None:
        all_runs = list_runs()
        if not all_runs:
            pytest.skip("no runs on disk")
        run_id = all_runs[0]["run_id"]
        info = get_run_info(run_id)
        assert info["run_id"] == run_id
        assert "tracks_present" in info
        assert "bertopic_variants" in info


class TestQueryCorpus:
    def test_query_corpus_handles_missing_run(self) -> None:
        """Missing run_id → returns dict with 'error' key, no exception."""
        with patch(
            "src.mcp_server.server._retriever_for",
            side_effect=FileNotFoundError("Run not found"),
        ):
            result = query_corpus(question="test", run_id="bogus")
        assert "error" in result
        assert result["answer"] == ""
        assert result["papers"] == []

    def test_query_corpus_returns_papers_with_real_retriever(self) -> None:
        """Patch the retriever + synthesizer; verify the returned shape."""
        from src.rag.retriever import CorpusPaper, RetrievedPaper
        from src.rag.synthesizer import SynthesisResult

        paper = CorpusPaper(
            uid="doi:test/1",
            title="A flow study",
            abstract="Flow in virtual reality.",
            year=2022,
            authors=["Alice"],
            doi="test/1",
            bertopic_topic_id=0,
        )
        retrieved = [RetrievedPaper(paper=paper, rrf_score=0.5, bm25_rank=1, dense_rank=2)]

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = retrieved

        with patch("src.mcp_server.server._retriever_for", return_value=mock_retriever):
            mock_synth = MagicMock()
            mock_synth.synthesize.return_value = SynthesisResult(
                answer_text="[MOCK] stub answer",
                used_mock=True,
                model_used=None,
                input_tokens=None,
                output_tokens=None,
            )
            with patch("src.mcp_server.server.Synthesizer", return_value=mock_synth):
                result = query_corpus(question="What is flow in VR?", year_start=2020)

        assert "answer" in result
        assert result["used_mock"] is True
        assert len(result["papers"]) == 1
        assert result["papers"][0]["uid"] == "doi:test/1"
        assert result["filters_applied"]["year_start"] == 2020
