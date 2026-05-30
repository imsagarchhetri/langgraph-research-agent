"""Tests for deterministic Markdown report rendering."""

from app.research_agent.models import (
    ExecutiveSummary,
    ResearchMetrics,
    ResearchPlan,
    ResearchRequest,
    SectionDraft,
    SectionPlan,
    Source,
)
from app.research_agent.reporting import render_report, slugify_filename


def test_render_report_includes_sources_metrics_and_audit() -> None:
    """Rendered Markdown should include stable operational and citation sections."""

    source = Source(title="LangGraph", url="https://docs.langchain.com/langgraph", snippet="Docs")
    request = ResearchRequest(topic="How do LangGraph research agents work?")
    plan = ResearchPlan(
        rationale="Cover workflow basics.",
        sections=[
            SectionPlan(
                name="Workflow",
                purpose="Explain the workflow.",
                search_queries=["LangGraph workflow"],
            )
        ],
    )
    section = SectionDraft(
        name="Workflow",
        markdown=f"## Workflow\n\nLangGraph uses graph nodes and edges [{source.id}].",
        source_ids=[source.id],
    )
    summary = ExecutiveSummary(
        bullets=[f"LangGraph supports graph workflows [{source.id}].", "Reports need audits."],
        implications=["Use typed state."],
    )

    markdown, audit = render_report(
        request=request,
        plan=plan,
        summary=summary,
        sections=[section],
        sources=[source],
        metrics=ResearchMetrics().mark_complete(),
        warnings=[],
    )

    assert "# Research Report" in markdown
    assert "## Sources" in markdown
    assert "## Citation Audit" in markdown
    assert source.id in markdown
    assert audit.citation_coverage == 1.0


def test_slugify_filename_produces_markdown_filename() -> None:
    """Report filenames should be safe enough for local filesystems."""

    filename = slugify_filename("Agentic RAG: Risks & Costs?")

    assert filename.startswith("agentic-rag-risks-costs-")
    assert filename.endswith(".md")
