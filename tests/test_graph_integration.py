"""Optional integration test for the compiled LangGraph workflow."""

import pytest

from app.research_agent.config import Settings
from app.research_agent.graph import build_default_agent
from app.research_agent.models import ResearchRequest


def test_mock_graph_runs_end_to_end_when_langgraph_is_installed() -> None:
    """Run the full graph in mock/sample mode when LangGraph is available."""

    pytest.importorskip("langgraph")

    settings = Settings(llm_provider="mock", search_provider="sample")
    agent = build_default_agent(settings)
    result = agent.run(
        ResearchRequest(
            topic="What are the production trade-offs of agentic RAG systems?",
            max_sections=2,
            max_sources_per_section=3,
        )
    )

    assert result.final_report.startswith("# Research Report")
    assert result.metrics.llm_calls >= 3
    assert result.metrics.search_calls >= 2
    assert result.sources
