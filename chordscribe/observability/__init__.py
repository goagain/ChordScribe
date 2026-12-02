"""Phase 5: OpenTelemetry tracing, GenAI span attributes, payload store, propagation."""

from chordscribe.observability.propagation import continued_trace, inject_context
from chordscribe.observability.tracing import (
    current_span,
    set_attributes,
    setup_tracing,
    shutdown_tracing,
    traced,
    tracer,
)

__all__ = ["continued_trace", "current_span", "inject_context", "set_attributes",
           "setup_tracing", "shutdown_tracing", "traced", "tracer"]
