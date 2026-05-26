"""LangGraph research agent package.

This package contains the production code for the project:

- `config` reads environment-driven runtime settings.
- `models` defines the typed contracts passed between UI, graph nodes, tools,
  evaluators, and reports.
- `search` implements swappable source-search adapters.
- `llm` implements swappable language-model adapters.
- `graph` wires planning, source search, section drafting, synthesis, and
  quality gates into a LangGraph workflow.

The package avoids importing optional heavy dependencies at module import time
where possible. That keeps tests fast and produces clearer error messages when a
runtime dependency such as `langgraph`, `streamlit`, or `litellm` is missing.
"""

from app.research_agent.config import Settings, load_settings
from app.research_agent.graph import ResearchAgent
from app.research_agent.models import ResearchRequest, ResearchResult

__all__ = [
    "ResearchAgent",
    "ResearchRequest",
    "ResearchResult",
    "Settings",
    "load_settings",
]
