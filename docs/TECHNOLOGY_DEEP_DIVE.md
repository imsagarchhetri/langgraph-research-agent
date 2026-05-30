# Technology Deep Dive - LangGraph Research Agent

This project teaches long-running research automation with an explicit graph. A research assistant is not just a single prompt that says "write a report." A useful research workflow needs planning, search, source collection, section drafting, citation management, synthesis, evaluation, and final rendering. LangGraph is used because this is a multi-step process with state, branches, and fan-in. The project shows how to turn a vague topic into a structured, cited Markdown report through a controlled pipeline.

The central technology is LangGraph's state machine. A graph represents the workflow as nodes and edges. Each node receives state, performs a bounded piece of work, and returns updated state. For research, the state includes topic, audience, plan, search results, section drafts, citation records, metrics, and final report text. This stateful design is much easier to reason about than a long chain of hidden prompts. If a section fails, you can inspect the state at that node. If citations are weak, you can debug the citation audit rather than the whole agent.

The graph uses a map/reduce shape. First, a planner creates a report outline. Then section workers can operate independently: each section searches for relevant sources and drafts a section. Finally, the workflow reduces those section outputs into an executive summary and final report. This pattern is common in agentic systems because it manages complexity. Instead of asking one model call to research everything, the work is decomposed into parallel or semi-parallel units with clearer responsibilities.

Search adapters provide the evidence layer. The project supports sample local search for keyless runs and Tavily-style live search for real web research. The adapter boundary is important. A research agent should not be coupled to one search provider. In an enterprise setting, the same interface could point to Azure AI Search, Microsoft Graph, Google Drive, Confluence, SharePoint, a document database, or a curated research corpus. Search is a tool, not the agent itself.

LLM access is also provider-neutral. The project uses a mock client locally and LiteLLM for production-style provider routing. LiteLLM can front OpenAI, Anthropic, Azure OpenAI, Ollama, and enterprise gateways. This keeps the graph code focused on workflow rather than provider syntax. A production research agent benefits from this separation because model choice may change by cost, latency, privacy, or quality requirements.

Pydantic schemas define the agent's structured outputs. The planner returns a structured plan. Section workers return structured section drafts. The final report has known fields. Metrics are typed. Citation objects are typed. This reduces prompt drift. Without schemas, each model call can return slightly different shapes, and downstream code becomes brittle. Typed schemas create a contract between the model layer and the workflow layer.

Citation grounding is a core topic. The project assigns stable source IDs such as `[S1A2B3]` and renders citations into the report. Citations are not only for aesthetics. They are the mechanism by which readers and automated checks can connect claims to evidence. A research agent that cannot show its sources is much less trustworthy. The project also audits citations so the final report can expose citation coverage and missing evidence.

The report renderer is deterministic. This is more important than it sounds. If Markdown assembly is controlled by code, the final artifact has stable structure. The model can focus on content, while the renderer handles headings, citations, metrics, and downloads. Deterministic rendering also helps tests because the final report format can be asserted.

The evaluation harness measures expected terms, citation coverage, cost, and latency. Research output is difficult to evaluate perfectly, but that does not mean it cannot be evaluated at all. Expected terms check whether the answer covers required ideas. Citation coverage checks whether claims are grounded. Cost and latency check operational viability. These evals give you a feedback loop for prompt changes, search changes, and model changes.

Streamlit provides the research console. A good research UI should let the user enter a topic and audience, inspect sources, see generated sections, view metrics, and download the report. The UI is also a debugging tool. If a report is weak, inspect the section results and source list. If citations are sparse, inspect the search adapter and citation audit.

Docker and the Makefile are production scaffolding. They do not make the agent intelligent, but they make it runnable. A portfolio project needs to show that the system can be installed, tested, and deployed in a repeatable way. Docker Compose gives a future path for adding a database, report storage, queue, or search service.

Observability is hinted through logging and local span helpers. Long-running agent workflows need traces. A trace should show when the planner ran, which searches were performed, which section workers ran, how long they took, which model was used, and where failure occurred. In production, those traces could go to OpenTelemetry, Langfuse, LangSmith, or a platform standard.

The project also teaches context management. Research tasks can collect more source material than fits into one model call. Planning, section-level drafting, and final synthesis help keep context bounded. A mature version would add explicit context compaction, source ranking, and chunk selection per section. The current design already shows the structure needed for that growth.

## How To Follow This Project

Start with the graph. Read the node names and state model before reading prompts. Understand the lifecycle: plan, search, draft sections, synthesize, audit, render. Then inspect the Pydantic models. The models tell you what each node is expected to produce.

Next, run the keyless CLI with a small topic. Open the generated Markdown report and identify where each part came from. Which node produced the outline? Which node produced a section? Which code inserted citations? Then run the Streamlit UI and inspect the source list and metrics.

After that, read the search adapter and LLM adapter. Notice that the graph does not care whether search is local sample data or Tavily. It also does not care whether the LLM is mock or LiteLLM. This separation is one of the main architectural lessons.

Then inspect the eval runner. Add or modify a golden case and see how expected terms and citation coverage behave. Finally, imagine replacing sample search with your company's document search. If you can identify exactly which adapter changes and which graph nodes stay the same, you have understood the project.
