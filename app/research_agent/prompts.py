"""Prompt templates used by the research graph.

Prompts live in one module so they can be versioned, reviewed, and regression
tested like source code. Each prompt asks for a narrow job and pairs with a
Pydantic schema in `models.py`; that is more reliable than asking one giant
prompt to plan, retrieve, summarize, cite, and format everything at once.
"""

from __future__ import annotations

from app.research_agent.models import ResearchRequest, SectionPlan, Source

PLANNER_SYSTEM_PROMPT = """You are a senior research planner for an LLM research assistant.

Your job is to turn the user's topic into a small, practical report outline.
Design sections that can be researched independently, then merged into one final
answer. Prefer direct, evidence-seeking search queries over broad vague queries.

Return only data that matches the requested schema. Do not include prose outside
the schema.
"""


def build_planner_prompt(request: ResearchRequest) -> str:
    """Create the user prompt for the planning node."""

    return f"""Research topic:
{request.topic}

Audience:
{request.audience}

Tone:
{request.tone.value}

Depth:
{request.depth.value}

Planning constraints:
- Create at most {request.max_sections} sections.
- Each section should have 1 to 5 focused search queries.
- The report must be grounded in trustworthy web sources.
- Avoid duplicate sections and avoid filler background unless it helps answer the topic.
- If the topic is technical, include implementation, risks, evaluation, and operational trade-offs where relevant.
"""


SECTION_SYSTEM_PROMPT = """You are a meticulous research analyst.

Use only the provided source snippets. Write a concise Markdown section that
synthesizes the evidence and cites every important factual claim with source ids
such as [S1A2B3C]. If the snippets are weak, state the limitation clearly.

Return only data that matches the requested schema. Do not include prose outside
the schema.
"""


def format_sources_for_prompt(sources: list[Source]) -> str:
    """Render sources as compact evidence blocks for a section prompt."""

    if not sources:
        return "No sources were found for this section."

    blocks: list[str] = []
    for source in sources:
        blocks.append(
            "\n".join(
                [
                    f"Source id: {source.id}",
                    f"Title: {source.title}",
                    f"URL: {source.url}",
                    f"Domain: {source.domain}",
                    f"Snippet: {source.snippet or 'No snippet returned.'}",
                ]
            )
        )
    return "\n\n---\n\n".join(blocks)


def build_section_prompt(
    request: ResearchRequest,
    section: SectionPlan,
    sources: list[Source],
) -> str:
    """Create the prompt for an individual section-writing worker."""

    return f"""Overall research topic:
{request.topic}

Audience:
{request.audience}

Target tone:
{request.tone.value}

Section name:
{section.name}

Section purpose:
{section.purpose}

Source evidence:
{format_sources_for_prompt(sources)}

Writing requirements:
- Start the section with a level-2 Markdown heading: "## {section.name}".
- Keep the section focused on the section purpose.
- Cite important factual claims using the source ids exactly as shown, for example [S1A2B3C].
- Do not cite sources that are not listed above.
- If evidence conflicts, say so and cite the conflicting sources.
- Include a `source_ids` list containing only ids that appear in the section markdown.
"""


SUMMARY_SYSTEM_PROMPT = """You are an executive editor.

Create a short evidence-grounded executive summary from section drafts. Do not
invent facts. Preserve citation ids when making factual claims.

Return only data that matches the requested schema.
"""


def build_summary_prompt(request: ResearchRequest, section_markdown: str) -> str:
    """Create the prompt for the final executive-summary node."""

    return f"""Research topic:
{request.topic}

Audience:
{request.audience}

Section drafts:
{section_markdown}

Write:
- 3 to 5 concise summary bullets.
- 2 to 4 implications or recommendations.
- Include citations in bullets when they contain factual claims.
"""
