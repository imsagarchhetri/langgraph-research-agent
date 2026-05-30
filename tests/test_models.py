"""Tests for typed request, source, and citation models."""

from app.research_agent.models import (
    ResearchRequest,
    Source,
    audit_citations,
    dedupe_sources,
    filter_sources_for_request,
)


def test_research_request_normalizes_domains() -> None:
    """Domain filters should be normalized before reaching search providers."""

    request = ResearchRequest(
        topic="How should agentic RAG systems be evaluated?",
        allowed_domains=["https://www.Example.com/docs", "example.com"],
        blocked_domains=["https://blocked.example/path"],
    )

    assert request.allowed_domains == ["example.com"]
    assert request.blocked_domains == ["blocked.example"]


def test_source_ids_are_stable_and_domain_is_normalized() -> None:
    """The same URL should always produce the same citation id."""

    first = Source(title="Doc", url="https://www.example.com/path", snippet="A")
    second = Source(title="Doc", url="https://www.example.com/path", snippet="B")

    assert first.id == second.id
    assert first.domain == "example.com"
    assert first.citation_token == f"[{first.id}]"


def test_dedupe_sources_preserves_first_seen_order() -> None:
    """Duplicate URLs should collapse without reordering unique sources."""

    first = Source(title="A", url="https://a.example", snippet="")
    duplicate = Source(title="A again", url="https://a.example", snippet="")
    second = Source(title="B", url="https://b.example", snippet="")

    assert dedupe_sources([first, duplicate, second]) == [first, second]


def test_filter_sources_for_request_applies_allow_and_block_lists() -> None:
    """Domain controls should be enforced after provider search results arrive."""

    request = ResearchRequest(
        topic="How do research agents cite evidence?",
        allowed_domains=["keep.example"],
        blocked_domains=["blocked.example"],
    )
    keep = Source(title="Keep", url="https://keep.example/a", snippet="")
    drop = Source(title="Drop", url="https://drop.example/a", snippet="")
    blocked = Source(title="Blocked", url="https://blocked.example/a", snippet="")

    assert filter_sources_for_request([keep, drop, blocked], request) == [keep]


def test_audit_citations_identifies_missing_and_uncited_sources() -> None:
    """Citation audit should catch references outside the source list."""

    source = Source(title="Keep", url="https://keep.example/a", snippet="")
    audit = audit_citations(f"Claim [{source.id}] and unsupported [SABCDEF].", [source])

    assert audit.cited_source_ids == [source.id, "SABCDEF"]
    assert audit.missing_source_ids == ["SABCDEF"]
    assert audit.uncited_source_ids == []
    assert audit.citation_coverage == 1.0
