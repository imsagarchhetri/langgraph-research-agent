"""Offline evaluation runner for the research agent.

This harness is intentionally lightweight but production-shaped. Each JSONL row
defines a topic, audience, expected terms, and a minimum citation coverage. The
runner executes the full graph, computes deterministic checks, and prints a
summary that can be used in CI or prompt iteration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.research_agent.config import load_settings
from app.research_agent.graph import build_default_agent
from app.research_agent.models import ResearchRequest, audit_citations


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load evaluation cases from a JSONL file."""

    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rows.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on {path}:{line_number}: {exc}") from exc
    return rows


def build_parser() -> argparse.ArgumentParser:
    """Create the eval CLI parser."""

    parser = argparse.ArgumentParser(description="Run offline evals for the research agent.")
    parser.add_argument("--dataset", default="eval/golden.jsonl", help="Path to JSONL eval dataset.")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force mock/sample providers even if the environment requests live providers.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the eval harness and return a process exit code."""

    args = build_parser().parse_args(argv)
    settings = load_settings()
    if args.mock:
        settings = settings.with_overrides(llm_provider="mock", search_provider="sample")

    agent = build_default_agent(settings)
    rows = _load_jsonl(Path(args.dataset))
    passed = 0
    results: list[dict[str, Any]] = []

    for row in rows:
        request = ResearchRequest(
            topic=row["topic"],
            audience=row.get("audience", "technical leadership"),
            max_sections=3,
            max_sources_per_section=4,
        )
        result = agent.run(request)
        report_lower = result.final_report.lower()
        expected_terms = [term.lower() for term in row.get("expected_terms", [])]
        missing_terms = [term for term in expected_terms if term not in report_lower]
        audit = audit_citations(result.final_report, result.sources)
        min_coverage = float(row.get("min_citation_coverage", 0.0))
        case_passed = not missing_terms and audit.citation_coverage >= min_coverage
        passed += int(case_passed)
        results.append(
            {
                "topic": request.topic,
                "passed": case_passed,
                "missing_terms": missing_terms,
                "citation_coverage": audit.citation_coverage,
                "min_citation_coverage": min_coverage,
                "cost": result.metrics.estimated_cost_usd,
                "latency_seconds": result.metrics.duration_seconds,
            }
        )

    print(json.dumps({"passed": passed, "total": len(rows), "cases": results}, indent=2))
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
