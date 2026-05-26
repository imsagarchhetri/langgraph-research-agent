# LangGraph Research Agent

A production-grade, long-running research agent that orchestrates a map/reduce workflow to generate deeply cited, multi-section reports.

## Overview
This system accepts a research topic, plans an intelligent report structure, searches source materials dynamically, drafts sections in parallel (fan-out), synthesizes an executive summary (fan-in), audits citations for hallucination, and returns a compiled Markdown report through a Streamlit UI.

It is designed to be provider-agnostic, supporting OpenAI, Anthropic, Azure OpenAI, or local models via LiteLLM, while ensuring structured, deterministic output generation via Pydantic.

## Key Capabilities
- **LangGraph Orchestration**: Robust state machine mapping out complex fan-out/fan-in research workflows.
- **Provider Agnostic**: Easily swap models (via LiteLLM) and search adapters (Tavily REST vs. local sample search).
- **Deep Citation Grounding**: Generates and strictly audits stable source references (e.g. `[S1A2B3]`).
- **Structured Pydantic Pipelines**: Enforces strict schemas for planning, drafting, and summarizing.
- **Offline Evaluation**: Built-in JSONL eval harnesses measuring expected term recall, citation coverage, latency, and cost.

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

### Running Locally (Keyless Mode)
By default, the `.env.example` points to local mocks (`LLM_PROVIDER=mock`, `SEARCH_PROVIDER=sample`), allowing you to test the architecture without spending API credits.

```bash
pytest
streamlit run ui/streamlit_app.py
```

### Running Live (Production Mode)
To run with live models and live web search:

```bash
cp .env.example .env
```

Update your `.env`:
```bash
LLM_PROVIDER=litellm
LLM_MODEL=openai/gpt-4o-mini
OPENAI_API_KEY=your_key_here
SEARCH_PROVIDER=tavily
TAVILY_API_KEY=your_key_here
```

Then launch the interface:
```bash
streamlit run ui/streamlit_app.py
```

You can also run headless tasks via the CLI:
```bash
python -m app.research_agent.cli \
  "What are the production trade-offs of agentic RAG systems?" \
  --audience "AI platform engineers" \
  --sections 4
```

## Docker Deployment

```bash
docker compose up --build
```
Access the Streamlit dashboard at `http://localhost:8501`.

## Offline Evaluation
Run the golden dataset through the evaluator to track drift across prompts, models, and costs:
```bash
python -m eval.run_eval --dataset eval/golden.jsonl --mock
```
