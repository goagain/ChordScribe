"""Phase 5: @traced, one trace per job, GenAI LLM/tool spans, payload store, propagation."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from chordscribe.observability import continued_trace, inject_context, traced, tracer
from chordscribe.observability.payloads import PayloadStore

_EXPORTER = InMemorySpanExporter()


def _install_provider() -> None:
    """The global provider can be set once per process; tests share one in-memory exporter."""
    current = trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        current.add_span_processor(SimpleSpanProcessor(_EXPORTER))
    else:
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(_EXPORTER))
        trace.set_tracer_provider(provider)


_install_provider()


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    _EXPORTER.clear()
    yield _EXPORTER
    _EXPORTER.clear()


def _by_name(finished: tuple[ReadableSpan, ...], prefix: str) -> list[ReadableSpan]:
    return [s for s in finished if s.name.startswith(prefix)]


# ---------------------------------------------------------------- decorator
def test_traced_names_attributes_results_and_errors(spans: InMemorySpanExporter) -> None:
    @traced(lambda x, y: f"add {x}", attributes=lambda x, y: {"x": x, "nested": {"y": y}},
            on_result=lambda r, span: span.set_attribute("result", r))
    def add(x: int, y: int) -> int:
        return x + y

    @traced("boom")
    def fail() -> None:
        raise ValueError("bad input")

    assert add(2, 3) == 5
    with pytest.raises(ValueError):
        fail()
    ok, err = spans.get_finished_spans()
    assert ok.name == "add 2" and ok.attributes["x"] == 2 and ok.attributes["result"] == 5
    assert json.loads(ok.attributes["nested"]) == {"y": 3}       # non-primitive -> JSON
    assert err.status.status_code == StatusCode.ERROR
    assert err.events[0].name == "exception"


def test_payload_store_dedupes_and_only_writes_when_recording(tmp_path: Path) -> None:
    store = PayloadStore(tmp_path)
    a, b = store.put({"x": 1}), store.put({"x": 1})
    assert a == b and (tmp_path / a).exists()
    store.attach(trace.INVALID_SPAN, "ref", {"big": "payload"})   # tracing off: no file
    assert len(list((tmp_path / "payloads").rglob("*.json"))) == 1


# ---------------------------------------------------------------- pipeline trace
def test_one_trace_per_job_with_stage_spans(spans: InMemorySpanExporter, tmp_path: Path,
                                           demo_render) -> None:  # type: ignore[no-untyped-def]
    from chordscribe.config import PipelineConfig
    from chordscribe.pipeline.runner import run_pipeline
    from tests.conftest import write_wav

    y, _ = demo_render
    src = write_wav(tmp_path / "song.wav", y[: 22050 * 8], 22050)
    cfg = PipelineConfig.model_validate({"cache_dir": str(tmp_path / "cache"),
                                         "separate": {"backend": "passthrough"},
                                         "score": {"pdf": False}})
    run_pipeline(src, cfg)
    finished = spans.get_finished_spans()
    [job] = _by_name(finished, "chordscribe.job")
    assert job.parent is None
    assert job.attributes["chordscribe.config.hash"] == cfg.output_hash()
    assert len(job.attributes["chordscribe.source.sha256"]) == 64
    stages = _by_name(finished, "stage ")
    assert [s.name for s in stages][:3] == ["stage extract", "stage separate", "stage rhythm"]
    assert {s.context.trace_id for s in finished} == {job.context.trace_id}
    assert all(s.parent.span_id == job.context.span_id for s in stages)
    assert not any(s.attributes["chordscribe.cache.hit"] for s in stages)

    spans.clear()
    run_pipeline(src, cfg)                                       # second run: all cached
    again = _by_name(spans.get_finished_spans(), "stage ")
    assert all(s.attributes["chordscribe.cache.hit"] for s in again)
    [job2] = _by_name(spans.get_finished_spans(), "chordscribe.job")
    assert job2.context.trace_id != job.context.trace_id        # a new trace per job


# ---------------------------------------------------------------- LLM + tool spans
def test_review_produces_genai_spans_with_payload_refs(spans: InMemorySpanExporter,
                                                       tmp_path: Path) -> None:
    from chordscribe.agent.stages import ReviewStage
    from chordscribe.config import AgentConfig, ChordConfig, LLMConfig, LLMTierConfig
    from chordscribe.llm.providers.scripted import (
        ScriptedProvider,
        text_response,
        tool_response,
    )
    from chordscribe.llm.types import ProviderError
    from tests.test_agent import _final, _stage_input

    final = text_response(_final(), model="claude-haiku-5-5")
    final.cache_read_tokens = 900                    # cached prefix on the second turn
    prov = ScriptedProvider([
        ProviderError("overloaded", retryable=True, status=529),           # retried once
        tool_response([("segment_profile", {"start": 0.0, "end": 2.0})],
                      model="claude-haiku-5-5"),
        final])
    llm = LLMConfig(provider="scripted", backoff_base_s=0.0,
                    cheap=LLMTierConfig(models=["claude-haiku-5-5"]))
    stage = ReviewStage(AgentConfig(enabled=True, routing="cheap", llm=llm), ChordConfig(),
                        provider=prov)
    inp, ctx = _stage_input(tmp_path)
    stage.run(inp, ctx)

    finished = spans.get_finished_spans()
    [review] = _by_name(finished, "agent.review")
    [conv] = _by_name(finished, "agent.conversation")
    assert conv.parent.span_id == review.context.span_id
    llm_spans = _by_name(finished, "llm chord_review")
    assert len(llm_spans) == 2                                    # two model turns
    first, second = sorted(llm_spans, key=lambda s: s.start_time)
    assert first.attributes["chordscribe.llm.degraded"] is True    # needed a retry
    assert first.attributes["chordscribe.prompt.ref"].startswith("review_chords@v1#")
    chats = sorted(_by_name(finished, "chat "), key=lambda s: s.start_time)
    assert len(chats) == 3                                        # error + 2 successes
    assert chats[0].status.status_code == StatusCode.ERROR
    assert any(e.name == "retry_scheduled" for e in chats[0].events)
    last = chats[-1]
    assert last.attributes["gen_ai.operation.name"] == "chat"
    assert last.attributes["gen_ai.request.model"] == "claude-haiku-5-5"
    assert last.attributes["gen_ai.usage.input_tokens"] == 100 + 900     # includes cache
    assert last.attributes["gen_ai.usage.cache_read.input_tokens"] == 900
    assert last.attributes["gen_ai.response.finish_reasons"] == ("end_turn",)
    assert last.attributes["chordscribe.llm.cost_usd"] > 0
    # prompt/response live outside the span (ADR-043): small refs, real files
    ref = last.attributes["chordscribe.payload.request"]
    assert len(ref) < 100 and (ctx.storage.root / ref).exists()
    payload = json.loads((ctx.storage.root / ref).read_text(encoding="utf-8"))
    assert "<task>" in json.dumps(payload)
    [tool] = _by_name(finished, "execute_tool segment_profile")
    assert tool.attributes["gen_ai.tool.name"] == "segment_profile"
    assert tool.attributes["gen_ai.tool.call.id"] == "toolu_0"
    assert tool.parent.span_id == conv.context.span_id
    assert (ctx.storage.root / tool.attributes["chordscribe.payload.tool_result"]).exists()


# ---------------------------------------------------------------- propagation
def test_context_crosses_a_serialized_job_boundary(spans: InMemorySpanExporter) -> None:
    """API enqueues a job (carrier stored as JSON in job metadata); the worker continues the
    same trace as a CONSUMER child — ADR-044."""
    with tracer().start_as_current_span("api.enqueue") as api_span:
        job_meta = json.dumps({"carrier": inject_context(), "audio": "x.wav"})
    assert "traceparent" in json.loads(job_meta)["carrier"]

    meta = json.loads(job_meta)                       # ... later, in another process
    with (continued_trace(meta["carrier"], "worker.job", queue="gpu") as worker_span,
          tracer().start_as_current_span("stage separate")):
        pass
    assert worker_span.get_span_context().trace_id == api_span.get_span_context().trace_id
    finished = {s.name: s for s in spans.get_finished_spans()}
    assert finished["worker.job"].parent.span_id == api_span.get_span_context().span_id
    assert finished["worker.job"].kind == SpanKind.CONSUMER
    assert finished["worker.job"].attributes["queue"] == "gpu"
    assert finished["stage separate"].parent.span_id == \
        finished["worker.job"].context.span_id

    with continued_trace(None, "orphan.job") as orphan:          # no carrier: new trace
        pass
    assert orphan.get_span_context().trace_id != api_span.get_span_context().trace_id


def test_tracing_off_means_no_extra_work(monkeypatch: pytest.MonkeyPatch,
                                         tmp_path: Path) -> None:
    """ADR-041: with the no-op tracer, decorated code runs unchanged, result hooks are skipped
    and no payload files are written."""
    import chordscribe.observability.tracing as tracing

    monkeypatch.setattr(tracing, "tracer", lambda: trace.NoOpTracer())
    hook_calls: list[object] = []

    @traced("noop", on_result=lambda r, span: hook_calls.append(r))
    def work(store: PayloadStore) -> int:
        store.attach(trace.get_current_span(), "ref", {"prompt": "x" * 10_000})
        return 42

    assert work(PayloadStore(tmp_path)) == 42
    assert hook_calls == []
    assert not (tmp_path / "payloads").exists()
