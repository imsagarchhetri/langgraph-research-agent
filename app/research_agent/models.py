"""Typed data contracts for the LangGraph research workflow.

Reliable agentic systems depend on explicit contracts. Every graph node, tool,
UI component, evaluator, and report renderer exchanges Pydantic models instead
of loose dictionaries. That makes failures easier to diagnose, gives prompts a
concrete schema to target, and lets tests validate behavior without a live LLM.
"""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator


class ReportTone(StrEnum):
    """Allowed report styles for the final research output."""

    EXECUTIVE = "executive"
    TECHNICAL = "technical"
    BALANCED = "balanced"


class ResearchDepth(StrEnum):
    """Search and synthesis depth requested by the user."""

    QUICK = "quick"
    STANDARD = "standard"
    DEEP = "deep"


class ResearchRequest(BaseModel):
    """Validated request submitted from Streamlit or the CLI.

    The model deliberately constrains unbounded inputs such as section count and
    source count. Those limits keep costs predictable and prevent a single UI
    submission from spawning an unexpectedly large fan-out graph.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    topic: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="The research question or topic the agent should investigate.",
    )
    audience: str = Field(
        default="technical leadership",
        min_length=2,
        max_length=160,
        description="The reader persona used to tune language and detail level.",
    )
    tone: ReportTone = Field(default=ReportTone.BALANCED)
    depth: ResearchDepth = Field(default=ResearchDepth.STANDARD)
    max_sections: int = Field(default=4, ge=1, le=8)
    max_sources_per_section: int = Field(default=5, ge=1, le=10)
    recency_days: int = Field(
        default=0,
        ge=0,
        le=3650,
        description="Optional freshness filter. Zero means no recency constraint.",
    )
    allowed_domains: list[str] = Field(
        default_factory=list,
        description="Optional domain allow-list passed to the search adapter.",
    )
    blocked_domains: list[str] = Field(
        default_factory=list,
        description="Optional domain deny-list applied after search results arrive.",
    )

    @field_validator("topic")
    @classmethod
    def normalize_topic(cls, value: str) -> str:
        """Collapse internal whitespace so prompts and filenames stay tidy."""

        return re.sub(r"\s+", " ", value).strip()

    @field_validator("allowed_domains", "blocked_domains")
    @classmethod
    def normalize_domains(cls, values: list[str]) -> list[str]:
        """Normalize domain filters to lowercase hostnames without protocols."""

        normalized: list[str] = []
        for raw_value in values:
            value = raw_value.strip().lower()
            if not value:
                continue
            if "://" in value:
                value = urlparse(value).netloc
            normalized.append(value.removeprefix("www."))
        return sorted(set(normalized))


class SectionPlan(BaseModel):
    """A single planned report section and the queries needed to research it."""

    name: str = Field(..., min_length=3, max_length=100)
    purpose: str = Field(..., min_length=10, max_length=500)
    search_queries: list[str] = Field(..., min_length=1, max_length=5)


class ResearchPlan(BaseModel):
    """Top-level plan created by the planner node before section fan-out."""

    rationale: str = Field(
        ...,
        min_length=10,
        max_length=1000,
        description="Short explanation of why the sections answer the request.",
    )
    sections: list[SectionPlan] = Field(..., min_length=1, max_length=8)


class Source(BaseModel):
    """Normalized source evidence returned by a search provider.

    The source id is stable across runs for the same URL. Stable ids let the
    section writers cite evidence using compact markers such as `[S1A2B3C]`
    without depending on result order.
    """

    title: str = Field(..., min_length=1, max_length=300)
    url: str = Field(..., min_length=8, max_length=2000)
    snippet: str = Field(default="", max_length=5000)
    query: str = Field(default="", max_length=500)
    score: float = Field(default=0.0, ge=0.0)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def id(self) -> str:
        """Return a short deterministic citation id derived from the URL."""

        digest = hashlib.sha1(self.url.encode("utf-8")).hexdigest()[:6].upper()
        return f"S{digest}"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def domain(self) -> str:
        """Return the normalized domain for filtering and display."""

        parsed = urlparse(self.url)
        return parsed.netloc.lower().removeprefix("www.")

    @property
    def citation_token(self) -> str:
        """Return the exact inline citation marker expected in reports."""

        return f"[{self.id}]"


class SectionDraft(BaseModel):
    """LLM-written section grounded in a specific set of cited sources."""

    name: str = Field(..., min_length=3, max_length=100)
    markdown: str = Field(
        ...,
        min_length=20,
        description="Section body in Markdown. Claims should include citation ids.",
    )
    source_ids: list[str] = Field(
        default_factory=list,
        description="Source ids the section actually used in citations.",
    )

    @field_validator("source_ids")
    @classmethod
    def unique_source_ids(cls, values: list[str]) -> list[str]:
        """Preserve source id order while removing accidental duplicates."""

        seen: set[str] = set()
        unique: list[str] = []
        for value in values:
            if value not in seen:
                unique.append(value)
                seen.add(value)
        return unique


class ExecutiveSummary(BaseModel):
    """Structured summary generated from all section drafts."""

    bullets: list[str] = Field(..., min_length=2, max_length=6)
    implications: list[str] = Field(default_factory=list, max_length=5)


class ResearchMetrics(BaseModel):
    """Operational metrics accumulated while the graph runs.

    These metrics are intentionally simple enough to display in Streamlit and to
    persist as JSON. Production systems can enrich them with trace ids, provider
    request ids, cost tables, queue latency, and per-node timing.
    """

    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    duration_seconds: float = 0.0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    search_calls: int = 0
    source_count: int = 0
    section_count: int = 0

    def mark_complete(self) -> ResearchMetrics:
        """Return a copy with completion timestamp and duration populated."""

        completed = datetime.now(UTC)
        duration = max(0.0, (completed - self.started_at).total_seconds())
        return self.model_copy(update={"completed_at": completed, "duration_seconds": duration})

    def add_llm_usage(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
    ) -> ResearchMetrics:
        """Return a copy with one more LLM call and token/cost usage added."""

        return self.model_copy(
            update={
                "llm_calls": self.llm_calls + 1,
                "prompt_tokens": self.prompt_tokens + prompt_tokens,
                "completion_tokens": self.completion_tokens + completion_tokens,
                "estimated_cost_usd": round(self.estimated_cost_usd + estimated_cost_usd, 8),
            }
        )

    def add_search_call(self, source_count: int) -> ResearchMetrics:
        """Return a copy with one more search call and source count added."""

        return self.model_copy(
            update={
                "search_calls": self.search_calls + 1,
                "source_count": self.source_count + source_count,
            }
        )


class MetricEvent(BaseModel):
    """Single usage event emitted by a graph node.

    Parallel graph workers should not mutate one shared metrics object because
    concurrent writes create merge ambiguity. Instead, each node emits small
    additive events, and the synthesis node aggregates them into
    `ResearchMetrics`.
    """

    kind: Literal["llm", "search"]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    source_count: int = 0


def aggregate_metric_events(
    events: list[MetricEvent],
    *,
    started_at: datetime,
    source_count: int,
    section_count: int,
) -> ResearchMetrics:
    """Aggregate additive graph events into one metrics object."""

    metrics = ResearchMetrics(started_at=started_at)
    for event in events:
        if event.kind == "llm":
            metrics = metrics.add_llm_usage(
                prompt_tokens=event.prompt_tokens,
                completion_tokens=event.completion_tokens,
                estimated_cost_usd=event.estimated_cost_usd,
            )
        elif event.kind == "search":
            metrics = metrics.add_search_call(source_count=event.source_count)
    return metrics.model_copy(
        update={
            "source_count": source_count,
            "section_count": section_count,
        }
    ).mark_complete()


class ResearchResult(BaseModel):
    """Final result returned by the agent and consumed by UI, CLI, and evals."""

    request: ResearchRequest
    plan: ResearchPlan
    sections: list[SectionDraft]
    sources: list[Source]
    final_report: str
    metrics: ResearchMetrics
    warnings: list[str] = Field(default_factory=list)


class CitationAudit(BaseModel):
    """Small deterministic quality report for citation coverage."""

    cited_source_ids: list[str]
    missing_source_ids: list[str]
    uncited_source_ids: list[str]
    citation_coverage: float = Field(ge=0.0, le=1.0)


def citation_ids_from_markdown(markdown: str) -> list[str]:
    """Extract citation ids such as `S1A2B3C` from Markdown text."""

    return sorted(set(re.findall(r"\[(S[A-F0-9]{6})\]", markdown)))


def dedupe_sources(sources: list[Source]) -> list[Source]:
    """Deduplicate sources by stable source id while preserving first-seen order."""

    seen: set[str] = set()
    unique: list[Source] = []
    for source in sources:
        if source.id in seen:
            continue
        unique.append(source)
        seen.add(source.id)
    return unique


def filter_sources_for_request(sources: list[Source], request: ResearchRequest) -> list[Source]:
    """Apply domain allow/deny lists after a search provider returns results."""

    filtered: list[Source] = []
    allowed = set(request.allowed_domains)
    blocked = set(request.blocked_domains)
    for source in sources:
        domain = source.domain
        if allowed and domain not in allowed:
            continue
        if domain in blocked:
            continue
        filtered.append(source)
    return filtered


def audit_citations(markdown: str, sources: list[Source]) -> CitationAudit:
    """Measure whether the report cites the sources it claims to use.

    This is not a semantic faithfulness evaluator. It is a cheap deterministic
    guardrail that catches common report-generation failures: missing citations,
    citations to ids that are not in the source list, and retrieved sources that
    never appear in the final report.
    """

    cited = citation_ids_from_markdown(markdown)
    available = [source.id for source in sources]
    available_set = set(available)
    cited_set = set(cited)
    missing = sorted(cited_set - available_set)
    uncited = sorted(available_set - cited_set)
    coverage = 0.0 if not available else (len(available_set - set(uncited)) / len(available))
    return CitationAudit(
        cited_source_ids=cited,
        missing_source_ids=missing,
        uncited_source_ids=uncited,
        citation_coverage=round(coverage, 4),
    )


OutputFormat = Literal["markdown", "json"]
