"""Lightweight observability helpers.

Production agent systems need traces, logs, token metrics, and cost visibility.
This module provides dependency-free logging and timing primitives while leaving
room for platform integrations:

- LangGraph/LangChain can emit LangSmith traces when environment variables are
  set.
- LiteLLM or an enterprise gateway can record provider-level cost and latency.
- This module's spans make local CLI/UI runs understandable even without those
  services.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager


def configure_logging(level: str = "INFO") -> None:
    """Configure human-readable application logging once."""

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


@contextmanager
def log_span(logger: logging.Logger, name: str, **fields: object) -> Iterator[None]:
    """Log the start and finish of a named operation with elapsed time."""

    start = time.perf_counter()
    logger.info("span.start %s %s", name, fields)
    try:
        yield
    except Exception:
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.exception("span.error %s elapsed_ms=%.2f", name, elapsed_ms)
        raise
    else:
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info("span.finish %s elapsed_ms=%.2f", name, elapsed_ms)
