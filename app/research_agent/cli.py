"""Command-line entrypoint for scripted research runs.

The Streamlit UI is the primary human interface, but production teams also need
repeatable batch execution. The CLI is useful for smoke tests, scheduled jobs,
offline evals, and quick demonstrations during code review.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.research_agent.config import load_settings
from app.research_agent.graph import build_default_agent
from app.research_agent.models import ReportTone, ResearchDepth, ResearchRequest
from app.research_agent.reporting import slugify_filename


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""

    parser = argparse.ArgumentParser(description="Run a LangGraph research report.")
    parser.add_argument("topic", help="Research topic or question.")
    parser.add_argument("--audience", default="technical leadership", help="Target reader persona.")
    parser.add_argument(
        "--tone",
        choices=[tone.value for tone in ReportTone],
        default=ReportTone.BALANCED.value,
        help="Report tone.",
    )
    parser.add_argument(
        "--depth",
        choices=[depth.value for depth in ResearchDepth],
        default=ResearchDepth.STANDARD.value,
        help="Research depth.",
    )
    parser.add_argument("--sections", type=int, default=None, help="Maximum report sections.")
    parser.add_argument(
        "--sources-per-section",
        type=int,
        default=None,
        help="Maximum sources retained per section.",
    )
    parser.add_argument("--out", default=None, help="Optional Markdown output path.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full structured result as JSON instead of Markdown.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""

    args = build_parser().parse_args(argv)
    settings = load_settings()
    request = ResearchRequest(
        topic=args.topic,
        audience=args.audience,
        tone=ReportTone(args.tone),
        depth=ResearchDepth(args.depth),
        max_sections=args.sections or settings.default_max_sections,
        max_sources_per_section=args.sources_per_section or settings.default_max_sources_per_section,
    )

    agent = build_default_agent(settings)
    result = agent.run(request)

    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        print(result.final_report)

    output_path = Path(args.out) if args.out else Path("reports") / slugify_filename(request.topic)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.final_report, encoding="utf-8")
    print(f"\nSaved report to {output_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
