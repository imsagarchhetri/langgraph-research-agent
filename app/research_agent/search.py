"""Search adapters used by the research graph.

The graph treats search as a typed tool. A search adapter receives a query and a
validated `ResearchRequest`, then returns normalized `Source` objects. That
contract makes it straightforward to add more providers later, such as Azure AI
Search, Bing Search, Google Programmable Search, an internal document index, or
Microsoft Graph.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import requests

from app.research_agent.config import Settings
from app.research_agent.models import (
    ResearchRequest,
    Source,
    dedupe_sources,
    filter_sources_for_request,
)


class SearchClient(Protocol):
    """Protocol implemented by all search providers."""

    def search(
        self,
        query: str,
        *,
        request: ResearchRequest,
        max_results: int,
    ) -> list[Source]:
        """Return normalized sources for one query."""


class SearchProviderError(RuntimeError):
    """Raised when a search provider fails or returns invalid data."""


@dataclass(frozen=True)
class SampleDocument:
    """Small local source used by the deterministic sample search provider."""

    title: str
    url: str
    snippet: str


SAMPLE_DOCUMENTS: tuple[SampleDocument, ...] = (
    SampleDocument(
        title="LangGraph Concepts: Workflows and Agents",
        url="https://docs.langchain.com/oss/python/langgraph/workflows-agents",
        snippet=(
            "LangGraph describes workflows and agents as graph-based systems where "
            "nodes run steps and edges control transitions, including fan-out and "
            "fan-in for parallel work."
        ),
    ),
    SampleDocument(
        title="LangGraph Persistence and Durable Execution",
        url="https://docs.langchain.com/oss/python/langgraph/persistence",
        snippet=(
            "LangGraph supports durable execution concepts such as checkpointing, "
            "state persistence, and resuming long-running workflows."
        ),
    ),
    SampleDocument(
        title="Tavily Search API Reference",
        url="https://docs.tavily.com/documentation/api-reference/endpoint/search",
        snippet=(
            "The Tavily Search endpoint returns search results with titles, URLs, "
            "content snippets, optional raw content, and relevance scores."
        ),
    ),
    SampleDocument(
        title="Streamlit Caching and Secrets",
        url="https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource",
        snippet=(
            "Streamlit cache_resource stores shared resources such as clients and "
            "model wrappers across reruns, while secrets can be managed outside code."
        ),
    ),
    SampleDocument(
        title="LiteLLM Provider Routing",
        url="https://docs.litellm.ai/docs/",
        snippet=(
            "LiteLLM offers a provider-agnostic interface for routing completion "
            "calls across OpenAI, Anthropic, Azure, and compatible model gateways."
        ),
    ),
    SampleDocument(
        title="RAG Evaluation Patterns",
        url="https://docs.ragas.io/",
        snippet=(
            "RAG systems are commonly evaluated for answer relevance, faithfulness, "
            "context precision, context recall, latency, and cost."
        ),
    ),
)


def _tokenize(text: str) -> set[str]:
    """Tokenize text for the simple sample-search scorer."""

    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 2}


class SampleSearchClient:
    """Deterministic local search provider for no-key demos and tests.

    The scorer is intentionally simple keyword overlap. It is not a replacement
    for real search; it exists so the Streamlit UI, graph shape, citation
    renderer, and evaluation harness can be exercised without network access.
    """

    def search(
        self,
        query: str,
        *,
        request: ResearchRequest,
        max_results: int,
    ) -> list[Source]:
        """Return the best matching local sample documents."""

        query_tokens = _tokenize(query)
        scored: list[tuple[float, SampleDocument]] = []
        for document in SAMPLE_DOCUMENTS:
            doc_tokens = _tokenize(f"{document.title} {document.snippet}")
            overlap = len(query_tokens & doc_tokens)
            score = overlap / math.sqrt(max(1, len(doc_tokens)))
            scored.append((score, document))

        scored.sort(key=lambda item: item[0], reverse=True)
        sources = [
            Source(
                title=document.title,
                url=document.url,
                snippet=document.snippet,
                query=query,
                score=round(score, 4),
            )
            for score, document in scored[:max_results]
        ]
        return filter_sources_for_request(dedupe_sources(sources), request)


class TavilySearchClient:
    """Tavily REST API search adapter.

    Tavily is a common search provider for LLM applications because it returns
    source snippets and optional raw content in a shape that is easy to feed
    into a RAG or research workflow. The adapter accepts an injectable `post`
    callable so tests can validate mapping logic without making network calls.
    """

    endpoint = "https://api.tavily.com/search"

    def __init__(
        self,
        settings: Settings,
        *,
        post: Callable[..., Any] | None = None,
    ) -> None:
        """Create a Tavily client from settings and an optional HTTP function."""

        if not settings.tavily_api_key:
            raise ValueError("TAVILY_API_KEY is required when SEARCH_PROVIDER=tavily.")
        self.settings = settings
        self._post = post or requests.post

    def search(
        self,
        query: str,
        *,
        request: ResearchRequest,
        max_results: int,
    ) -> list[Source]:
        """Search Tavily and return normalized source objects."""

        payload: dict[str, Any] = {
            "api_key": self.settings.tavily_api_key,
            "query": query,
            "search_depth": self.settings.tavily_search_depth,
            "max_results": max_results,
            "include_raw_content": self.settings.tavily_include_raw_content,
        }
        if request.allowed_domains:
            payload["include_domains"] = request.allowed_domains
        if request.blocked_domains:
            payload["exclude_domains"] = request.blocked_domains
        if request.recency_days:
            payload["days"] = request.recency_days

        try:
            response = self._post(
                self.endpoint,
                json=payload,
                timeout=self.settings.tavily_timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            raise SearchProviderError(f"Tavily search failed for query {query!r}: {exc}") from exc

        results = data.get("results")
        if not isinstance(results, list):
            raise SearchProviderError("Tavily response did not contain a results list.")

        sources: list[Source] = []
        for result in results:
            if not isinstance(result, dict):
                continue
            url = str(result.get("url") or "").strip()
            title = str(result.get("title") or url or "Untitled source").strip()
            if not url:
                continue
            snippet = str(result.get("raw_content") or result.get("content") or "").strip()
            score_raw = result.get("score") or 0.0
            try:
                score = float(score_raw)
            except (TypeError, ValueError):
                score = 0.0
            sources.append(
                Source(
                    title=title,
                    url=url,
                    snippet=snippet,
                    query=query,
                    score=max(0.0, score),
                )
            )

        return filter_sources_for_request(dedupe_sources(sources), request)


def build_search_client(settings: Settings) -> SearchClient:
    """Factory used by UI, CLI, and evals to construct the configured search tool."""

    if settings.search_provider == "sample":
        return SampleSearchClient()
    if settings.search_provider == "tavily":
        return TavilySearchClient(settings)
    raise ValueError(f"Unsupported search provider: {settings.search_provider}")
