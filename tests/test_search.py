"""Tests for source-search adapters."""

from app.research_agent.config import Settings
from app.research_agent.models import ResearchRequest
from app.research_agent.search import SampleSearchClient, TavilySearchClient


class FakeResponse:
    """Minimal requests-like response used to test Tavily mapping."""

    def raise_for_status(self) -> None:
        """Pretend the HTTP request succeeded."""

    def json(self) -> dict:
        """Return a Tavily-shaped payload."""

        return {
            "results": [
                {
                    "title": "LangGraph docs",
                    "url": "https://docs.langchain.com/oss/python/langgraph/overview",
                    "content": "LangGraph helps build stateful agents.",
                    "score": 0.91,
                }
            ]
        }


def test_sample_search_returns_normalized_sources() -> None:
    """Sample search should work without network access or API keys."""

    request = ResearchRequest(topic="LangGraph workflows and research agents")
    sources = SampleSearchClient().search(
        "LangGraph workflows",
        request=request,
        max_results=3,
    )

    assert len(sources) == 3
    assert all(source.id.startswith("S") for source in sources)
    assert sources[0].query == "LangGraph workflows"


def test_tavily_search_maps_response_to_sources() -> None:
    """Tavily adapter should convert provider results into project Source models."""

    captured_payload: dict = {}

    def fake_post(url: str, *, json: dict, timeout: int) -> FakeResponse:
        captured_payload.update({"url": url, "json": json, "timeout": timeout})
        return FakeResponse()

    settings = Settings(
        search_provider="tavily",
        tavily_api_key="test-key",
        tavily_timeout_seconds=7,
    )
    request = ResearchRequest(
        topic="LangGraph research agents",
        allowed_domains=["docs.langchain.com"],
    )
    client = TavilySearchClient(settings, post=fake_post)
    sources = client.search("LangGraph overview", request=request, max_results=2)

    assert captured_payload["json"]["api_key"] == "test-key"
    assert captured_payload["json"]["include_domains"] == ["docs.langchain.com"]
    assert captured_payload["timeout"] == 7
    assert len(sources) == 1
    assert sources[0].title == "LangGraph docs"
    assert sources[0].domain == "docs.langchain.com"
