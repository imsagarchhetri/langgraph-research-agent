"""Markdown report rendering and deterministic quality checks.

The graph uses LLMs for planning, section writing, and executive summarization.
The final Markdown assembly is deterministic on purpose. A renderer is easier
to test than a final free-form prompt, and it guarantees that source lists,
metrics, and warnings are consistently included in every report.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

from app.research_agent.models import (
    CitationAudit,
    ExecutiveSummary,
    ResearchMetrics,
    ResearchPlan,
    ResearchRequest,
    SectionDraft,
    Source,
    audit_citations,
    citation_ids_from_markdown,
    dedupe_sources,
)


def slugify_filename(value: str, suffix: str = "md") -> str:
    """Convert a research topic into a safe report filename."""

    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    slug = slug[:80] or "research-report"
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{slug}-{timestamp}.{suffix}"


def ensure_section_has_citations(section: SectionDraft, sources: list[Source]) -> SectionDraft:
    """Add a warning-style citation sentence if a section forgot citations.

    This is a last-resort repair step. The ideal path is for the LLM to cite
    claims correctly. In production, repeated repairs should become eval
    failures and prompt/tool improvements.
    """

    if citation_ids_from_markdown(section.markdown):
        return section
    if not sources:
        return section
    first = sources[0]
    repaired_markdown = (
        section.markdown.rstrip()
        + f"\n\n_Evidence note: this section is grounded primarily in {first.citation_token}._"
    )
    return section.model_copy(update={"markdown": repaired_markdown, "source_ids": [first.id]})


def render_source_list(sources: list[Source]) -> str:
    """Render sources as a stable Markdown reference list."""

    if not sources:
        return "No sources were retrieved."

    lines: list[str] = []
    for source in sources:
        snippet = source.snippet.strip()
        if len(snippet) > 240:
            snippet = snippet[:237].rstrip() + "..."
        lines.append(
            f"- [{source.id}] [{source.title}]({source.url})"
            f" — {source.domain}"
            + (f" — {snippet}" if snippet else "")
        )
    return "\n".join(lines)


def render_metrics(metrics: ResearchMetrics) -> str:
    """Render operational metrics in Markdown."""

    return "\n".join(
        [
            f"- LLM calls: {metrics.llm_calls}",
            f"- Search calls: {metrics.search_calls}",
            f"- Sources retrieved: {metrics.source_count}",
            f"- Sections written: {metrics.section_count}",
            f"- Prompt tokens: {metrics.prompt_tokens}",
            f"- Completion tokens: {metrics.completion_tokens}",
            f"- Estimated model cost: ${metrics.estimated_cost_usd:.6f}",
            f"- Runtime: {metrics.duration_seconds:.2f}s",
        ]
    )


def render_citation_audit(audit: CitationAudit) -> str:
    """Render a short citation audit section for the report."""

    return "\n".join(
        [
            f"- Citation coverage: {audit.citation_coverage:.0%}",
            f"- Cited source ids: {', '.join(audit.cited_source_ids) or 'none'}",
            f"- Citations missing from source list: {', '.join(audit.missing_source_ids) or 'none'}",
            f"- Retrieved but uncited source ids: {', '.join(audit.uncited_source_ids) or 'none'}",
        ]
    )


def render_report(
    *,
    request: ResearchRequest,
    plan: ResearchPlan,
    summary: ExecutiveSummary,
    sections: list[SectionDraft],
    sources: list[Source],
    metrics: ResearchMetrics,
    warnings: list[str],
) -> tuple[str, CitationAudit]:
    """Assemble the final Markdown report and return its citation audit."""

    unique_sources = dedupe_sources(sources)
    body = "\n\n".join(section.markdown.strip() for section in sections)
    pre_audit_markdown = "\n\n".join(
        [
            "# Research Report",
            f"**Topic:** {request.topic}",
            f"**Audience:** {request.audience}",
            "## Executive Summary",
            "\n".join(f"- {bullet}" for bullet in summary.bullets),
            "## Implications",
            "\n".join(f"- {item}" for item in summary.implications) or "- No implications generated.",
            body,
            "## Sources",
            render_source_list(unique_sources),
        ]
    )
    audit = audit_citations(pre_audit_markdown, unique_sources)

    warnings_block = "\n".join(f"- {warning}" for warning in warnings) or "- No warnings."
    final = "\n\n".join(
        [
            pre_audit_markdown,
            "## Quality Notes",
            warnings_block,
            "## Citation Audit",
            render_citation_audit(audit),
            "## Operational Metrics",
            render_metrics(metrics),
            "## Research Plan",
            f"Rationale: {plan.rationale}",
            "\n".join(
                f"- {section.name}: {section.purpose}" for section in plan.sections
            ),
        ]
    )
    return final, audit
