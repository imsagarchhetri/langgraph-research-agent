"""Streamlit UI for the LangGraph research agent.

The UI is intentionally operational rather than marketing-oriented. It exposes
the controls a real analyst or engineer needs: topic, audience, depth, provider
mode, source limits, report download, source inspection, metrics, and warnings.
"""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from app.research_agent.config import Settings, load_settings
from app.research_agent.graph import build_default_agent
from app.research_agent.models import ReportTone, ResearchDepth, ResearchRequest
from app.research_agent.reporting import slugify_filename

st.set_page_config(
    page_title="LangGraph Research Agent",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _read_secret(name: str, default: str | None = None) -> str | None:
    """Read a Streamlit secret without failing when secrets are not configured."""

    try:
        return st.secrets.get(name, default)  # type: ignore[no-any-return]
    except Exception:
        return default


def _settings_from_sidebar(base: Settings) -> Settings:
    """Render sidebar controls and return the selected runtime settings."""

    st.sidebar.header("Runtime")
    llm_provider = st.sidebar.selectbox(
        "LLM provider",
        ["mock", "litellm"],
        index=0 if base.llm_provider == "mock" else 1,
        help="Mock mode is deterministic and keyless. LiteLLM mode calls real providers.",
    )
    search_provider = st.sidebar.selectbox(
        "Search provider",
        ["sample", "tavily"],
        index=0 if base.search_provider == "sample" else 1,
        help="Sample mode is deterministic and keyless. Tavily mode performs live web search.",
    )
    model = st.sidebar.text_input(
        "Model",
        value=base.llm_model,
        help="LiteLLM model string, such as openai/gpt-4o-mini or azure/gpt-4o.",
    )
    temperature = st.sidebar.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=float(base.llm_temperature),
        step=0.05,
    )
    max_tokens = st.sidebar.number_input(
        "Max tokens per call",
        min_value=256,
        max_value=8000,
        value=int(base.llm_max_tokens),
        step=128,
    )

    tavily_secret = _read_secret("TAVILY_API_KEY", base.tavily_api_key)
    return base.with_overrides(
        llm_provider=llm_provider,
        search_provider=search_provider,
        llm_model=model,
        llm_temperature=float(temperature),
        llm_max_tokens=int(max_tokens),
        tavily_api_key=tavily_secret,
    )


@st.cache_resource(show_spinner=False)
def _cached_agent(settings: Settings) -> Any:
    """Build and cache the compiled LangGraph app for the selected settings."""

    return build_default_agent(settings)


def _render_metrics(result_payload: dict[str, Any]) -> None:
    """Render compact metrics from the serialized result payload."""

    metrics = result_payload["metrics"]
    cols = st.columns(5)
    cols[0].metric("LLM calls", metrics["llm_calls"])
    cols[1].metric("Search calls", metrics["search_calls"])
    cols[2].metric("Sources", metrics["source_count"])
    cols[3].metric("Runtime", f"{metrics['duration_seconds']:.2f}s")
    cols[4].metric("Cost", f"${metrics['estimated_cost_usd']:.4f}")


def main() -> None:
    """Render the full Streamlit application."""

    base_settings = load_settings()
    settings = _settings_from_sidebar(base_settings)

    st.title("LangGraph Research Agent")
    st.caption("Evidence-led research workspace")

    with st.form("research-form"):
        topic = st.text_area(
            "Research topic",
            value="What are the production trade-offs of agentic RAG systems?",
            height=100,
        )
        left, middle, right = st.columns(3)
        audience = left.text_input("Audience", value="AI platform engineers")
        tone = middle.selectbox("Tone", [tone.value for tone in ReportTone], index=2)
        depth = right.selectbox("Depth", [depth.value for depth in ResearchDepth], index=1)

        left, middle, right = st.columns(3)
        max_sections = left.slider("Max sections", min_value=1, max_value=8, value=4)
        max_sources = middle.slider("Sources per section", min_value=1, max_value=10, value=5)
        recency_days = right.number_input("Recency days", min_value=0, max_value=3650, value=0)

        allowed_domains = st.text_input(
            "Allowed domains",
            value="",
            help="Optional comma-separated allow-list, e.g. docs.langchain.com,docs.streamlit.io.",
        )
        blocked_domains = st.text_input(
            "Blocked domains",
            value="",
            help="Optional comma-separated deny-list.",
        )
        submitted = st.form_submit_button("Run research", type="primary")

    if not submitted:
        st.info("Ready.")
        return

    request = ResearchRequest(
        topic=topic,
        audience=audience,
        tone=ReportTone(tone),
        depth=ResearchDepth(depth),
        max_sections=max_sections,
        max_sources_per_section=max_sources,
        recency_days=int(recency_days),
        allowed_domains=[item.strip() for item in allowed_domains.split(",") if item.strip()],
        blocked_domains=[item.strip() for item in blocked_domains.split(",") if item.strip()],
    )

    try:
        agent = _cached_agent(settings)
        with st.spinner("Running LangGraph research workflow..."):
            result = agent.run(request)
    except Exception as exc:
        st.error(f"Research run failed: {exc}")
        st.stop()

    result_payload = result.model_dump(mode="json")
    _render_metrics(result_payload)

    if result.warnings:
        st.warning("\n".join(f"- {warning}" for warning in result.warnings))

    report_tab, sources_tab, plan_tab, json_tab = st.tabs(["Report", "Sources", "Plan", "JSON"])

    with report_tab:
        st.markdown(result.final_report)
        st.download_button(
            "Download Markdown",
            result.final_report,
            file_name=slugify_filename(request.topic),
            mime="text/markdown",
        )

    with sources_tab:
        if result.sources:
            st.dataframe(
                [
                    {
                        "id": source.id,
                        "title": source.title,
                        "domain": source.domain,
                        "url": source.url,
                        "score": source.score,
                    }
                    for source in result.sources
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No sources were returned.")

    with plan_tab:
        st.write(result.plan.rationale)
        for section in result.plan.sections:
            with st.expander(section.name, expanded=True):
                st.write(section.purpose)
                st.code("\n".join(section.search_queries), language="text")

    with json_tab:
        st.download_button(
            "Download JSON",
            json.dumps(result_payload, indent=2),
            file_name=slugify_filename(request.topic, suffix="json"),
            mime="application/json",
        )
        st.json(result_payload)


if __name__ == "__main__":
    main()
