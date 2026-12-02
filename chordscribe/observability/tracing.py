"""OpenTelemetry setup and the ``@traced`` decorator (ADR-041).

Tracing is off unless ``setup_tracing`` installs an SDK provider (CLI ``--trace``, env
``CHORDSCRIBE_TRACING``). Without it the OTel API is a no-op, so the decorators cost ~nothing.
"""

from __future__ import annotations

import functools
import json
import logging
import os
from collections.abc import Callable, Mapping
from typing import Any, Literal, ParamSpec, TypeVar

from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

from chordscribe.version import version

log = logging.getLogger("chordscribe.observability")

TRACER_NAME = "chordscribe"
Exporter = Literal["none", "console", "otlp"]

P = ParamSpec("P")
R = TypeVar("R")

_provider: Any = None


def tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME)


def setup_tracing(exporter: Exporter | None = None, service_name: str | None = None) -> bool:
    """Install the SDK tracer provider. Returns True if tracing is now on."""
    global _provider
    exporter = exporter or os.environ.get("CHORDSCRIBE_TRACING", "none")  # type: ignore[assignment]
    if exporter == "none" or _provider is not None:
        return _provider is not None
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        ConsoleSpanExporter,
        SimpleSpanProcessor,
    )

    resource = Resource.create({
        "service.name": service_name or os.environ.get("OTEL_SERVICE_NAME", "chordscribe"),
        "service.version": version(),
    })
    provider = TracerProvider(resource=resource)
    if exporter == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    elif exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        # Endpoint from OTEL_EXPORTER_OTLP_ENDPOINT (default http://localhost:4318).
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    else:
        raise ValueError(f"unknown trace exporter {exporter!r}")
    trace.set_tracer_provider(provider)
    _provider = provider
    log.info("Tracing on (%s exporter)", exporter)
    return True


def shutdown_tracing() -> None:
    """Flush pending spans (call before the process exits)."""
    if _provider is not None:
        _provider.force_flush()
        _provider.shutdown()


def _attr_value(value: Any) -> Any:
    if isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list | tuple) and all(isinstance(v, bool | int | float | str)
                                               for v in value):
        return list(value)
    return json.dumps(value, default=str, ensure_ascii=False)


def set_attributes(span: Span, attributes: Mapping[str, Any]) -> None:
    """Set attributes, dropping None and JSON-encoding anything OTel can't store."""
    for key, value in attributes.items():
        if value is not None:
            span.set_attribute(key, _attr_value(value))


def traced(name: str | Callable[..., str], *,
           attributes: Callable[..., Mapping[str, Any]] | None = None,
           on_result: Callable[[Any, Span], None] | None = None,
           kind: SpanKind = SpanKind.INTERNAL) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Run the function inside a span.

    ``name`` and ``attributes`` may be callables receiving the function's arguments;
    ``on_result(result, span)`` adds attributes known only afterwards. Exceptions are recorded
    on the span (status ERROR) and re-raised.
    """
    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            span_name = name(*args, **kwargs) if callable(name) else name
            with tracer().start_as_current_span(span_name, kind=kind,
                                                record_exception=False) as span:
                if attributes is not None and span.is_recording():
                    set_attributes(span, attributes(*args, **kwargs))
                try:
                    result = fn(*args, **kwargs)
                except BaseException as e:
                    span.record_exception(e)
                    span.set_status(Status(StatusCode.ERROR, f"{type(e).__name__}: {e}"))
                    raise
                if on_result is not None and span.is_recording():
                    on_result(result, span)
                return result
        return wrapper
    return decorator


def current_span() -> Span:
    return trace.get_current_span()
