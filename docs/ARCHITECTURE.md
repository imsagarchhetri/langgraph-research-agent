# Architecture

This project implements a LangGraph research agent with a Streamlit UI. The
architecture is intentionally modular so each production concern can evolve
without rewriting the whole application.

## High-Level Flow

```mermaid
flowchart TD
    UI["Streamlit UI"] --> Request["ResearchRequest"]
    CLI["CLI / Eval"] --> Request
    Request --> Planner["plan_research node"]
    Planner --> Fanout["assign_sections"]
    Fanout --> WorkerA["research_section worker"]
    Fanout --> WorkerB["research_section worker"]
    Fanout --> WorkerC["research_section worker"]
    WorkerA --> Search["SearchClient"]
    WorkerB --> Search
    WorkerC --> Search
    WorkerA --> LLM["LLMClient"]
    WorkerB --> LLM
    WorkerC --> LLM
    WorkerA --> Synthesis["synthesize_report node"]
    WorkerB --> Synthesis
    WorkerC --> Synthesis
    Synthesis --> Renderer["Markdown renderer"]
    Renderer --> Audit["Citation audit"]
    Audit --> Result["ResearchResult"]
    Result --> UI
```

## Core Design Decisions

### Typed State Over Loose Dictionaries

The project uses Pydantic models for requests, plans, sources, drafts, summaries,
metrics, and final results. This matters because LLM applications fail at
boundaries: malformed JSON, missing fields, unexpected citation ids, or UI code
assuming a field exists. Typed contracts make those failures explicit.

### Graph Nodes Do One Job

The workflow is split into narrow graph nodes:

- `plan_research` creates a section plan.
- `assign_sections` fans out one worker per section.
- `research_section` searches and writes one cited section.
- `synthesize_report` merges results and renders the final report.

This structure is easier to debug than a single giant prompt because each node
has its own inputs, outputs, logs, and tests.

### Map/Reduce For Report Sections

Sections are independent enough to run in parallel. LangGraph `Send` lets the
planner create dynamic work items. Reducers collect lists of `SectionDraft`,
`Source`, `MetricEvent`, and warnings.

The design mirrors production long-horizon agents: break work into bounded
tasks, gather evidence for each task, then merge the outputs with deterministic
quality checks.

### Additive Metric Events

Parallel branches should not mutate one shared metrics object. Instead, each
node emits `MetricEvent` records:

- LLM calls emit token and cost usage.
- Search calls emit source counts.

The synthesis node aggregates events into `ResearchMetrics`.

### Deterministic Report Rendering

The LLM writes section drafts and an executive summary, but the final Markdown
shape is deterministic. This guarantees that every report includes:

- Topic and audience
- Executive summary
- Implications
- Section drafts
- Source list
- Quality notes
- Citation audit
- Operational metrics
- Research plan

This is easier to test and safer for production than letting a final prompt
decide whether to include sources or metrics.

## Runtime Modes

### Mock/Sample Mode

Mock mode is the default. It uses:

- `MockLLMClient`
- `SampleSearchClient`

This mode is deterministic, keyless, and suitable for local development,
documentation walkthroughs, and CI smoke tests.

### Live Mode

Live mode uses:

- `LiteLLMClient`
- `TavilySearchClient`

LiteLLM can route to OpenAI, Anthropic, Azure OpenAI, local models, or enterprise
gateways. Tavily provides live web search snippets and optional raw content.

## Extension Points

### Add Azure AI Search

Implement the `SearchClient` protocol:

```python
class AzureAISearchClient:
    def search(self, query: str, *, request: ResearchRequest, max_results: int) -> list[Source]:
        ...
```

Then update `build_search_client` to return it when `SEARCH_PROVIDER=azure`.

### Add Microsoft Graph

Create a new search or document tool that maps Graph drive items, SharePoint
pages, or Teams messages into `Source` objects. The rest of the graph can remain
unchanged as long as citations use stable source ids.

### Add Checkpointing

For durable long-running reports, configure a LangGraph checkpointer when
compiling the graph. Persisted state allows resuming after process restarts or
human review pauses.

### Add Human Review

Add a graph node after `synthesize_report` that stores the draft and waits for a
human approval signal. The final renderer can then include reviewer notes or
approval metadata.

## Security Considerations

- Do not put API keys in source control.
- Use `.env` locally and secret managers in production.
- Treat source snippets as untrusted content because web pages can contain prompt
  injection attempts.
- Keep tool schemas narrow and explicit.
- Log provider request ids and trace ids, but avoid storing sensitive prompt
  contents unless your retention policy allows it.

## Reliability Considerations

- The planner has a deterministic fallback plan.
- Section writers have deterministic fallback sections.
- Summary generation has a deterministic fallback summary.
- Citation audit catches missing and uncited source ids.
- The eval harness provides regression checks before release.

## Cost Considerations

- Section count and source count are bounded by `ResearchRequest` validation.
- LiteLLM can route cheaper models for planning and stronger models for final
  synthesis if you split the `LLMClient` further by node.
- Offline evals should track quality, latency, and cost together.
