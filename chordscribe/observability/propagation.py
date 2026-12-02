"""Trace context across process boundaries: API -> RQ worker -> GPU worker (ADR-044).

The producer puts ``inject_context()`` (a small dict of W3C headers) into the job's metadata;
the consumer wraps its work in ``continued_trace(carrier, name)``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import propagate
from opentelemetry.trace import Span, SpanKind

from chordscribe.observability.tracing import set_attributes, tracer


def inject_context() -> dict[str, str]:
    """W3C trace context (traceparent/tracestate/baggage) of the current span, JSON-safe."""
    carrier: dict[str, str] = {}
    propagate.inject(carrier)
    return carrier


@contextmanager
def continued_trace(carrier: Mapping[str, str] | None, name: str,
                    **attributes: Any) -> Iterator[Span]:
    """Start ``name`` as a child of the producer's span (a new trace if no carrier)."""
    ctx = propagate.extract(dict(carrier or {}))
    with tracer().start_as_current_span(name, context=ctx, kind=SpanKind.CONSUMER) as span:
        set_attributes(span, attributes)
        yield span
