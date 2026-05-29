"""LangGraph workflow for the production-style research agent.

The graph follows a map/reduce architecture:

1. `plan_research` turns the user request into a typed section plan.
2. `assign_sections` fans out one worker per section with LangGraph `Send`.
3. `research_section` searches sources and writes a cited section draft.
4. `synthesize_report` merges drafts, creates an executive summary, audits
   citations, aggregates metrics, and renders the final Markdown report.

The implementation keeps graph nodes small and dependency-injected. That makes
the workflow easy to test, lets the UI run in mock mode, and lets production
swap model/search providers without changing graph topology.
"""

from __future__ import annotations

import logging
import operator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any, TypedDict

from app.research_agent.config import Settings, load_settings
from app.research_agent.llm import (
    ChatMessage,
    LLMClient,
    LLMResponseError,
    LLMUsage,
    build_llm_client,
)
from app.research_agent.models import (
    ExecutiveSummary,
    MetricEvent,
    ResearchMetrics,
    ResearchPlan,
    ResearchRequest,
    ResearchResult,
    SectionDraft,
    SectionPlan,
    Source,
    aggregate_metric_events,
    dedupe_sources,
)
from app.research_agent.observability import configure_logging, log_span
from app.research_agent.prompts import (
    PLANNER_SYSTEM_PROMPT,
    SECTION_SYSTEM_PROMPT,
    SUMMARY_SYSTEM_PROMPT,
    build_planner_prompt,
    build_section_prompt,
    build_summary_prompt,
)
from app.research_agent.reporting import ensure_section_has_citations, render_report
from app.research_agent.search import SearchClient, SearchProviderError, build_search_client

logger = logging.getLogger(__name__)


class ResearchGraphState(TypedDict, total=False):
    """State shared by graph nodes.

    Lists that receive writes from parallel branches use `operator.add` reducers.
    This is the LangGraph-friendly way to collect section drafts, sources,
    warnings, and metric events from multiple workers.
    """

    request: ResearchRequest
    started_at: datetime
    plan: ResearchPlan
    sections: Annotated[list[SectionDraft], operator.add]
    sources: Annotated[list[Source], operator.add]
    warnings: Annotated[list[str], operator.add]
    metric_events: Annotated[list[MetricEvent], operator.add]
    metrics: ResearchMetrics
    final_report: str


class SectionWorkerState(TypedDict):
    """Input payload sent to one section worker through LangGraph `Send`."""

    request: ResearchRequest
    section_plan: SectionPlan


@dataclass(frozen=True)
class ResearchGraphDependencies:
    """Dependency bundle injected into graph node closures."""

    settings: Settings
    llm: LLMClient
    search: SearchClient


def _metric_from_usage(usage: LLMUsage) -> MetricEvent:
    """Convert provider usage metadata into an additive graph metric event."""

    return MetricEvent(
        kind="llm",
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        estimated_cost_usd=usage.estimated_cost_usd,
    )


def _fallback_plan(request: ResearchRequest) -> ResearchPlan:
    """Create a deterministic plan when the planner model fails."""

    return ResearchPlan(
        rationale=(
            "Fallback plan used because the planner model did not return a valid "
            "schema. The sections still cover context, evidence, risk, and action."
        ),
        sections=[
            SectionPlan(
                name="Current State",
                purpose="Explain the current state of the topic using available sources.",
                search_queries=[f"{request.topic} current state", f"{request.topic} overview"],
            ),
            SectionPlan(
                name="Evidence",
                purpose="Summarize source-backed evidence relevant to the research question.",
                search_queries=[f"{request.topic} evidence", f"{request.topic} research"],
            ),
            SectionPlan(
                name="Risks and Recommendations",
                purpose="Identify limitations and practical next steps.",
                search_queries=[f"{request.topic} risks", f"{request.topic} recommendations"],
            ),
        ][: request.max_sections],
    )


def _fallback_section(section: SectionPlan, sources: list[Source], reason: str) -> SectionDraft:
    """Create a cited section when the section-writing model fails."""

    citation = sources[0].citation_token if sources else ""
    source_ids = [sources[0].id] if sources else []
    markdown = (
        f"## {section.name}\n\n"
        f"The section writer could not produce a validated structured response. "
        f"Available evidence should be reviewed manually before using this section "
        f"in a high-stakes setting {citation}.\n\n"
        f"Reason: {reason}"
    )
    return SectionDraft(name=section.name, markdown=markdown, source_ids=source_ids)


def _fallback_summary(sections: list[SectionDraft]) -> ExecutiveSummary:
    """Create a deterministic executive summary when summary generation fails."""

    citation_ids: list[str] = []
    for section in sections:
        citation_ids.extend(section.source_ids)
    citation = f"[{citation_ids[0]}]" if citation_ids else ""
    return ExecutiveSummary(
        bullets=[
            f"The report completed with a deterministic fallback summary {citation}.",
            "Review the section-level findings and citation audit before sharing externally.",
            "Use live LLM mode plus offline evals for production-grade report quality.",
        ],
        implications=[
            "Investigate the summary-model failure in traces or logs.",
            "Keep deterministic renderers and citation audits in the release path.",
        ],
    )


def _order_sections(plan: ResearchPlan, sections: list[SectionDraft]) -> list[SectionDraft]:
    """Return section drafts in the same order as the planner produced them."""

    by_name = {section.name: section for section in sections}
    ordered: list[SectionDraft] = []
    for planned in plan.sections:
        if planned.name in by_name:
            ordered.append(by_name[planned.name])
    remaining = [section for section in sections if section.name not in {item.name for item in ordered}]
    return [*ordered, *remaining]


def build_research_graph(deps: ResearchGraphDependencies) -> Any:
    """Build and compile the LangGraph workflow.

    LangGraph is imported lazily so unit tests that exercise pure helper
    functions do not need the optional runtime dependency installed.
    """

    try:
        from langgraph.graph import END, START, StateGraph
        from langgraph.types import Send
    except ImportError as exc:
        raise RuntimeError(
            "LangGraph is not installed. Run `pip install -r requirements.txt` "
            "from this project directory."
        ) from exc

    def plan_research(state: ResearchGraphState) -> ResearchGraphState:
        """Plan the research report and emit a planner metric event."""

        request = state["request"]
        with log_span(logger, "plan_research", topic=request.topic):
            try:
                result = deps.llm.complete_model(
                    [
                        ChatMessage(role="system", content=PLANNER_SYSTEM_PROMPT),
                        ChatMessage(role="user", content=build_planner_prompt(request)),
                    ],
                    ResearchPlan,
                )
                plan = result.value.model_copy(
                    update={"sections": result.value.sections[: request.max_sections]}
                )
                warnings: list[str] = []
                metric_events = [_metric_from_usage(result.usage)]
            except Exception as exc:
                plan = _fallback_plan(request)
                warnings = [f"Planner fallback was used: {exc}"]
                metric_events = []

        return {"plan": plan, "warnings": warnings, "metric_events": metric_events}

    def assign_sections(state: ResearchGraphState) -> list[Any]:
        """Fan out one section worker for every planned section."""

        request = state["request"]
        plan = state["plan"]
        return [
            Send("research_section", {"request": request, "section_plan": section})
            for section in plan.sections
        ]

    def research_section(state: SectionWorkerState) -> ResearchGraphState:
        """Search for sources and write one cited section draft."""

        request = state["request"]
        section = state["section_plan"]
        all_sources: list[Source] = []
        warnings: list[str] = []
        metric_events: list[MetricEvent] = []

        with log_span(logger, "research_section", section=section.name):
            for query in section.search_queries:
                try:
                    results = deps.search.search(
                        query,
                        request=request,
                        max_results=request.max_sources_per_section,
                    )
                    all_sources.extend(results)
                    metric_events.append(MetricEvent(kind="search", source_count=len(results)))
                except SearchProviderError as exc:
                    warnings.append(f"Search failed for query {query!r}: {exc}")

            section_sources = dedupe_sources(all_sources)[: request.max_sources_per_section]
            try:
                result = deps.llm.complete_model(
                    [
                        ChatMessage(role="system", content=SECTION_SYSTEM_PROMPT),
                        ChatMessage(
                            role="user",
                            content=build_section_prompt(request, section, section_sources),
                        ),
                    ],
                    SectionDraft,
                )
                draft = result.value
                metric_events.append(_metric_from_usage(result.usage))
            except (LLMResponseError, RuntimeError, ValueError) as exc:
                draft = _fallback_section(section, section_sources, str(exc))
                warnings.append(f"Section fallback was used for {section.name}: {exc}")

            draft = ensure_section_has_citations(draft, section_sources)

        return {
            "sections": [draft],
            "sources": section_sources,
            "warnings": warnings,
            "metric_events": metric_events,
        }

    def synthesize_report(state: ResearchGraphState) -> ResearchGraphState:
        """Merge section drafts, summarize, audit citations, and render Markdown."""

        request = state["request"]
        plan = state["plan"]
        sections = _order_sections(plan, state.get("sections", []))
        sources = dedupe_sources(state.get("sources", []))
        warnings = list(state.get("warnings", []))
        metric_events = list(state.get("metric_events", []))

        with log_span(logger, "synthesize_report", sections=len(sections), sources=len(sources)):
            try:
                section_markdown = "\n\n".join(section.markdown for section in sections)
                summary_result = deps.llm.complete_model(
                    [
                        ChatMessage(role="system", content=SUMMARY_SYSTEM_PROMPT),
                        ChatMessage(
                            role="user",
                            content=build_summary_prompt(request, section_markdown),
                        ),
                    ],
                    ExecutiveSummary,
                )
                summary = summary_result.value
                summary_metric = _metric_from_usage(summary_result.usage)
                metric_events.append(summary_metric)
            except Exception as exc:
                summary = _fallback_summary(sections)
                warnings.append(f"Summary fallback was used: {exc}")

            metrics = aggregate_metric_events(
                metric_events,
                started_at=state.get("started_at", datetime.now(UTC)),
                source_count=len(sources),
                section_count=len(sections),
            )

            first_report, first_audit = render_report(
                request=request,
                plan=plan,
                summary=summary,
                sections=sections,
                sources=sources,
                metrics=metrics,
                warnings=warnings,
            )
            quality_warnings: list[str] = []
            if first_audit.missing_source_ids:
                quality_warnings.append(
                    "Final report cited ids that were not present in the source list: "
                    + ", ".join(first_audit.missing_source_ids)
                )
            if sources and first_audit.citation_coverage < 0.35:
                quality_warnings.append(
                    "Citation coverage is low; review prompts, retrieved source quality, or report length."
                )

            final_warnings = [*warnings, *quality_warnings]
            final_report, _ = render_report(
                request=request,
                plan=plan,
                summary=summary,
                sections=sections,
                sources=sources,
                metrics=metrics,
                warnings=final_warnings,
            )

        return {
            "sections": [],
            "sources": [],
            "warnings": quality_warnings,
            "metric_events": [],
            "metrics": metrics,
            "final_report": final_report or first_report,
        }

    builder = StateGraph(ResearchGraphState)
    builder.add_node("plan_research", plan_research)
    builder.add_node("research_section", research_section)
    builder.add_node("synthesize_report", synthesize_report)

    builder.add_edge(START, "plan_research")
    builder.add_conditional_edges("plan_research", assign_sections, ["research_section"])
    builder.add_edge("research_section", "synthesize_report")
    builder.add_edge("synthesize_report", END)
    return builder.compile()


class ResearchAgent:
    """Small application service around the compiled LangGraph workflow."""

    def __init__(self, deps: ResearchGraphDependencies) -> None:
        """Create the service and compile the graph once."""

        self.deps = deps
        configure_logging(deps.settings.log_level)
        self._graph = build_research_graph(deps)

    def run(self, request: ResearchRequest) -> ResearchResult:
        """Run a complete research workflow for one user request."""

        started_at = datetime.now(UTC)
        initial_state: ResearchGraphState = {
            "request": request,
            "started_at": started_at,
            "sections": [],
            "sources": [],
            "warnings": [],
            "metric_events": [],
        }
        output: ResearchGraphState = self._graph.invoke(initial_state)
        sections = _order_sections(output["plan"], output.get("sections", []))
        sources = dedupe_sources(output.get("sources", []))
        metrics = output.get("metrics") or ResearchMetrics(started_at=started_at).mark_complete()
        return ResearchResult(
            request=request,
            plan=output["plan"],
            sections=sections,
            sources=sources,
            final_report=output.get("final_report", ""),
            metrics=metrics,
            warnings=output.get("warnings", []),
        )


def build_default_agent(settings: Settings | None = None) -> ResearchAgent:
    """Create a fully wired research agent from environment settings."""

    resolved_settings = settings or load_settings()
    deps = ResearchGraphDependencies(
        settings=resolved_settings,
        llm=build_llm_client(resolved_settings),
        search=build_search_client(resolved_settings),
    )
    return ResearchAgent(deps)
