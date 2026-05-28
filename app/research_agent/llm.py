"""Language-model adapters for the research graph.

The graph depends on the small `LLMClient` protocol defined here rather than on
OpenAI, Anthropic, Azure OpenAI, or LiteLLM directly. That separation gives the
project three production benefits:

1. Tests can use `MockLLMClient` without network access or API keys.
2. Production can route through LiteLLM or an enterprise model gateway.
3. The graph receives validated Pydantic objects instead of brittle raw strings.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from app.research_agent.config import Settings
from app.research_agent.models import ExecutiveSummary, ResearchPlan, SectionDraft, SectionPlan

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass(frozen=True)
class ChatMessage:
    """A provider-neutral chat message.

    LiteLLM and most modern model providers accept `role` + `content` messages.
    Keeping our own small type avoids leaking a provider SDK type into graph
    nodes and keeps tests easy to read.
    """

    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        """Convert the message into the dictionary expected by LiteLLM."""

        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class LLMUsage:
    """Token and cost metadata returned by one model call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0


@dataclass(frozen=True)
class StructuredLLMResult(Generic[TModel]):
    """Validated model response plus usage information."""

    value: TModel
    usage: LLMUsage
    raw_text: str = ""


class LLMClient(Protocol):
    """Protocol implemented by all language-model clients."""

    def complete_model(
        self,
        messages: list[ChatMessage],
        response_model: type[TModel],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> StructuredLLMResult[TModel]:
        """Return a validated Pydantic object from a chat completion."""


class LLMResponseError(RuntimeError):
    """Raised when a provider response cannot be parsed or validated."""


def _estimate_tokens(text: str) -> int:
    """Cheap token estimate used in mock mode.

    The estimate is intentionally simple: roughly four characters per token.
    Production runs should rely on provider usage metadata or gateway logs.
    """

    return max(1, len(text) // 4)


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from a model response.

    Most providers follow schema instructions, but real systems need defensive
    parsing because models sometimes wrap JSON in Markdown fences or explanatory
    text. This helper accepts clean JSON first, then falls back to extracting the
    first fenced or brace-delimited object.
    """

    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped, flags=re.IGNORECASE).strip()
        stripped = re.sub(r"```$", "", stripped).strip()

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if not match:
        raise LLMResponseError("Model response did not contain a JSON object.")

    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise LLMResponseError("Model response JSON was not an object.")
    return parsed


class MockLLMClient:
    """Deterministic local model used for tests, demos, and offline walkthroughs.

    The mock is deliberately schema-aware. It returns valid `ResearchPlan`,
    `SectionDraft`, and `ExecutiveSummary` objects so developers can exercise
    the whole graph, UI, and eval harness before connecting live providers.
    """

    def complete_model(
        self,
        messages: list[ChatMessage],
        response_model: type[TModel],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> StructuredLLMResult[TModel]:
        """Return deterministic structured output for the requested schema."""

        prompt = "\n\n".join(message.content for message in messages)
        value: BaseModel
        if response_model is ResearchPlan:
            value = self._plan(prompt)
        elif response_model is SectionDraft:
            value = self._section(prompt)
        elif response_model is ExecutiveSummary:
            value = self._summary(prompt)
        else:
            raise LLMResponseError(f"MockLLMClient does not know schema {response_model!r}.")

        raw = value.model_dump_json()
        usage = LLMUsage(
            prompt_tokens=_estimate_tokens(prompt),
            completion_tokens=_estimate_tokens(raw),
            estimated_cost_usd=0.0,
        )
        return StructuredLLMResult(value=value, usage=usage)  # type: ignore[arg-type]

    def _plan(self, prompt: str) -> ResearchPlan:
        """Create a practical four-part research plan from the prompt text."""

        topic_match = re.search(r"Research topic:\s*(.+?)(?:\n\n|$)", prompt, re.DOTALL)
        topic = topic_match.group(1).strip() if topic_match else "the requested topic"
        section_limit_match = re.search(r"at most\s+(\d+)\s+sections", prompt, re.IGNORECASE)
        max_sections = int(section_limit_match.group(1)) if section_limit_match else 4

        candidates = [
            SectionPlan(
                name="Context and Current State",
                purpose=f"Establish what is known about {topic} and why it matters.",
                search_queries=[f"{topic} overview current state", f"{topic} key evidence"],
            ),
            SectionPlan(
                name="Evidence and Source Findings",
                purpose="Summarize the strongest evidence found in external sources.",
                search_queries=[f"{topic} research findings", f"{topic} case studies"],
            ),
            SectionPlan(
                name="Risks and Limitations",
                purpose="Identify uncertainty, failure modes, and evidence gaps.",
                search_queries=[f"{topic} risks limitations", f"{topic} challenges"],
            ),
            SectionPlan(
                name="Practical Recommendations",
                purpose="Translate the findings into concrete next steps for the audience.",
                search_queries=[f"{topic} best practices recommendations"],
            ),
        ]
        return ResearchPlan(
            rationale="The plan moves from context to evidence, then risk, then action.",
            sections=candidates[:max_sections],
        )

    def _section(self, prompt: str) -> SectionDraft:
        """Draft one section using the cited source ids present in the prompt."""

        name_match = re.search(r"Section name:\s*(.+?)(?:\n\n|$)", prompt, re.DOTALL)
        name = name_match.group(1).strip() if name_match else "Research Findings"
        source_ids = sorted(set(re.findall(r"Source id:\s*(S[A-F0-9]{6})", prompt)))
        citation = f"[{source_ids[0]}]" if source_ids else ""
        second_citation = f"[{source_ids[1]}]" if len(source_ids) > 1 else citation
        evaluation_note = ""
        if re.search(r"\bevaluat(?:e|ion|ing)\b", prompt, flags=re.IGNORECASE):
            evaluation_note = (
                " For evaluation-heavy work, teams should track faithfulness, "
                "latency, cost, and regression quality with repeatable offline "
                f"cases {citation}."
            )

        markdown = (
            f"## {name}\n\n"
            f"The available evidence indicates that this section should focus on the "
            f"most decision-relevant facts rather than broad background {citation}. "
            f"Across the retrieved material, the recurring operational theme is to "
            f"connect claims to inspectable sources and call out uncertainty when the "
            f"evidence is incomplete {second_citation}."
            f"{evaluation_note}"
        )
        return SectionDraft(name=name, markdown=markdown, source_ids=source_ids[:2])

    def _summary(self, prompt: str) -> ExecutiveSummary:
        """Summarize section drafts using the first citations found."""

        source_ids = sorted(set(re.findall(r"\[(S[A-F0-9]{6})\]", prompt)))
        citation = f"[{source_ids[0]}]" if source_ids else ""
        return ExecutiveSummary(
            bullets=[
                f"The research supports a grounded, source-cited answer to the topic {citation}.",
                "The strongest output pattern is to separate evidence, uncertainty, and action.",
                "Production evaluation should track faithfulness, quality, latency, cost, and citation coverage.",
            ],
            implications=[
                "Use citation audits and offline evals before trusting automated reports.",
                "Keep provider, search, and rendering layers swappable for maintainability.",
            ],
        )


class LiteLLMClient:
    """LLM client that routes model calls through LiteLLM.

    LiteLLM supports OpenAI, Anthropic, Azure OpenAI, local OpenAI-compatible
    models, and enterprise gateways behind a single `completion` function. This
    adapter asks the model for JSON matching the requested Pydantic schema, then
    validates the response locally before giving it to the graph.
    """

    def __init__(self, settings: Settings) -> None:
        """Create a LiteLLM client from runtime settings."""

        self.settings = settings

    def complete_model(
        self,
        messages: list[ChatMessage],
        response_model: type[TModel],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> StructuredLLMResult[TModel]:
        """Call LiteLLM and validate the JSON response against `response_model`."""

        try:
            from litellm import completion, completion_cost
        except ImportError as exc:
            raise RuntimeError(
                "LiteLLM is not installed. Run `pip install -r requirements.txt`."
            ) from exc

        schema = json.dumps(response_model.model_json_schema(), indent=2)
        schema_message = ChatMessage(
            role="system",
            content=(
                "Return only valid JSON. The JSON must match this schema exactly. "
                "Do not wrap the response in Markdown fences.\n\n"
                f"{schema}"
            ),
        )
        payload_messages = [schema_message, *messages]

        response = completion(
            model=self.settings.llm_model,
            messages=[message.to_dict() for message in payload_messages],
            temperature=self.settings.llm_temperature if temperature is None else temperature,
            max_tokens=self.settings.llm_max_tokens if max_tokens is None else max_tokens,
        )

        content = response["choices"][0]["message"]["content"] or ""
        parsed_json = _extract_json_object(content)
        try:
            value = response_model.model_validate(parsed_json)
        except ValidationError as exc:
            raise LLMResponseError(
                f"Model response failed schema validation for {response_model.__name__}: {exc}"
            ) from exc

        usage_payload = response.get("usage") or {}
        prompt_tokens = int(usage_payload.get("prompt_tokens") or 0)
        completion_tokens = int(usage_payload.get("completion_tokens") or 0)

        try:
            cost = float(completion_cost(completion_response=response))
        except Exception:
            cost = 0.0

        return StructuredLLMResult(
            value=value,
            usage=LLMUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                estimated_cost_usd=cost,
            ),
            raw_text=content,
        )


def build_llm_client(settings: Settings) -> LLMClient:
    """Factory used by UI, CLI, and evals to construct the configured LLM."""

    if settings.llm_provider == "mock":
        return MockLLMClient()
    if settings.llm_provider == "litellm":
        return LiteLLMClient(settings)
    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
