"""Tests for the deterministic mock LLM client."""

from app.research_agent.llm import ChatMessage, MockLLMClient
from app.research_agent.models import ExecutiveSummary, ResearchPlan, SectionDraft
from app.research_agent.prompts import PLANNER_SYSTEM_PROMPT


def test_mock_llm_returns_research_plan_schema() -> None:
    """Mock mode should produce a valid ResearchPlan for offline runs."""

    result = MockLLMClient().complete_model(
        [
            ChatMessage(role="system", content=PLANNER_SYSTEM_PROMPT),
            ChatMessage(
                role="user",
                content="Research topic:\nAgentic RAG\n\nPlanning constraints:\n- Create at most 2 sections.",
            ),
        ],
        ResearchPlan,
    )

    assert len(result.value.sections) == 2
    assert result.usage.prompt_tokens > 0


def test_mock_llm_returns_section_with_citations() -> None:
    """Mock section generation should cite source ids from the prompt."""

    result = MockLLMClient().complete_model(
        [
            ChatMessage(
                role="user",
                content="Section name:\nEvidence\n\nSource id: SABC123\nSource id: SDEF456",
            )
        ],
        SectionDraft,
    )

    assert result.value.name == "Evidence"
    assert "[SABC123]" in result.value.markdown
    assert result.value.source_ids == ["SABC123", "SDEF456"]


def test_mock_llm_returns_executive_summary_schema() -> None:
    """Mock summary generation should return the expected summary model."""

    result = MockLLMClient().complete_model(
        [ChatMessage(role="user", content="Draft [SABC123]")],
        ExecutiveSummary,
    )

    assert len(result.value.bullets) >= 2
    assert "[SABC123]" in result.value.bullets[0]
