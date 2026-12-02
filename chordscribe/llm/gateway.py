"""The LLM gateway: every model call goes through ``Gateway.complete`` (ADR-033/034).

Per call: rate-limit -> provider call with retries (exponential backoff + full jitter,
honouring retry-after) -> on exhausted retries / model unavailable / refusal, the next model
in the tier's fallback chain -> cost -> ledger record.
"""

from __future__ import annotations

import json
import logging
import random
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from opentelemetry.trace import Span, Status, StatusCode

from chordscribe.config import LLMConfig
from chordscribe.llm.pricing import cost_usd
from chordscribe.llm.ratelimit import RateLimiter
from chordscribe.llm.types import (
    CallRecord,
    GatewayError,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Provider,
    ProviderError,
    ProviderResponse,
    Tier,
)
from chordscribe.observability.payloads import PayloadStore
from chordscribe.observability.tracing import set_attributes, traced, tracer

log = logging.getLogger("chordscribe.llm")


def _request_payload(request: LLMRequest) -> dict[str, object]:
    return {"purpose": request.purpose, "prompt": request.prompt_ref, "system": request.system,
            "messages": request.messages, "tools": [t["name"] for t in request.tools],
            "output_schema": request.output_schema}


def _llm_attributes(self: Gateway, request: LLMRequest, tier: Tier) -> dict[str, object]:
    return {"chordscribe.llm.purpose": request.purpose, "chordscribe.llm.tier": tier,
            "chordscribe.prompt.ref": request.prompt_ref,
            "gen_ai.provider.name": self.provider.name}


def _llm_result(resp: LLMResponse, span: Span) -> None:
    set_attributes(span, {
        "chordscribe.llm.served_model": resp.model, "chordscribe.llm.cost_usd": resp.cost_usd,
        "chordscribe.llm.attempts": resp.attempts, "chordscribe.llm.fallbacks": resp.fallbacks,
        "chordscribe.llm.degraded": resp.attempts > 1 or bool(resp.fallbacks),
        "gen_ai.response.finish_reasons": [resp.stop_reason]})


def estimate_tokens(request: LLMRequest) -> int:
    """Rough input size for rate limiting (~4 characters per token)."""
    blob = json.dumps([request.system, request.messages, request.tools], default=str)
    return max(1, len(blob) // 4)


class Gateway:
    def __init__(self, config: LLMConfig, provider: Provider, ledger_path: Path | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 rng: random.Random | None = None) -> None:
        self.config = config
        self.provider = provider
        self.ledger_path = ledger_path
        self.clock = clock
        self.sleep = sleep
        self.rng = rng or random.Random()
        self.limiter = RateLimiter(config.requests_per_minute, config.input_tokens_per_minute,
                                   clock=clock, sleep=sleep)
        self.records: list[CallRecord] = []
        self._lock = threading.Lock()
        self.payloads = PayloadStore(ledger_path.parent) if ledger_path is not None else None

    # ------------------------------------------------------------------ public
    @traced(lambda self, request, tier: f"llm {request.purpose}", attributes=_llm_attributes,
            on_result=_llm_result)
    def complete(self, request: LLMRequest, tier: Tier) -> LLMResponse:
        tier_cfg = self.config.cheap if tier == "cheap" else self.config.strong
        tried: list[str] = []
        last_error: str = "no models configured"
        for model in tier_cfg.models:
            try:
                resp, attempts, latency = self._call_with_retries(request, model,
                                                                  tier_cfg.effort)
            except ProviderError as e:
                tried.append(model)
                last_error = f"{model}: {e}"
                self._record(request, tier, model, None, error=str(e), fallbacks=tried[:-1])
                if not e.fallback_ok:
                    raise GatewayError(last_error) from e
                log.warning("LLM %s failed (%s); falling back", model, e)
                continue
            if resp.stop_reason == "refusal" and model != tier_cfg.models[-1]:
                tried.append(model)
                self._record(request, tier, model, resp, fallbacks=tried[:-1],
                             error="refusal", attempts=attempts, latency=latency)
                log.warning("LLM %s refused; falling back", model)
                continue
            out = LLMResponse(**vars(resp), requested_model=model, tier=tier,
                              cost_usd=cost_usd(resp.model, resp.input_tokens,
                                                resp.output_tokens, resp.cache_read_tokens,
                                                resp.cache_write_tokens),
                              latency_s=round(latency, 3), attempts=attempts,
                              fallbacks=tried)
            self._record(request, tier, model, resp, fallbacks=tried, attempts=attempts,
                         latency=latency)
            return out
        raise GatewayError(f"all models failed for {request.purpose}: {last_error}")

    def usage(self) -> LLMUsage:
        return LLMUsage.from_records(self.provider.name, self.records)

    # ------------------------------------------------------------------ internals
    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        cap = min(self.config.backoff_max_s, self.config.backoff_base_s * 2 ** attempt)
        delay = self.rng.uniform(0, cap)                       # full jitter
        return max(delay, retry_after or 0.0)

    def _call_with_retries(self, request: LLMRequest, model: str, effort: str | None
                           ) -> tuple[ProviderResponse, int, float]:
        est = estimate_tokens(request)
        attempt = 0
        while True:
            # One span per provider attempt, GenAI conventions (ADR-042). The Anthropic SDK's
            # own CLIENT span nests inside it.
            with tracer().start_as_current_span(f"chat {model}",
                                                record_exception=False) as span:
                set_attributes(span, {
                    "gen_ai.operation.name": "chat", "gen_ai.provider.name": self.provider.name,
                    "gen_ai.request.model": model,
                    "gen_ai.request.max_tokens": request.max_tokens,
                    "chordscribe.llm.effort": effort, "chordscribe.llm.attempt": attempt + 1,
                    "chordscribe.prompt.ref": request.prompt_ref})
                if self.payloads is not None:
                    self.payloads.attach(span, "chordscribe.payload.request",
                                         _request_payload(request))
                waited = self.limiter.acquire(model, est)
                if waited:
                    span.add_event("rate_limited", {"waited_s": round(waited, 3)})
                t0 = self.clock()
                try:
                    resp = self.provider.complete(request, model, effort)
                except ProviderError as e:
                    span.record_exception(e)
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    set_attributes(span, {"error.type": f"http_{e.status}" if e.status
                                          else "provider_error"})
                    if not e.retryable or attempt >= self.config.max_retries:
                        raise
                    delay = self._backoff(attempt, e.retry_after)
                    span.add_event("retry_scheduled", {"delay_s": round(delay, 3)})
                    log.info("LLM %s retryable error (%s); retry %d in %.1fs", model, e,
                             attempt + 1, delay)
                    self.sleep(delay)
                    attempt += 1
                    continue
                latency = self.clock() - t0
                self._span_usage(span, resp)
                self.limiter.settle(model, est, resp.input_tokens + resp.cache_read_tokens
                                    + resp.cache_write_tokens)
                return resp, attempt + 1, latency

    def _span_usage(self, span: Span, resp: ProviderResponse) -> None:
        """GenAI usage semantics: input_tokens INCLUDES cache reads and writes (unlike the
        Messages API response, which the ledger keeps) - ADR-042."""
        set_attributes(span, {
            "gen_ai.response.model": resp.model, "gen_ai.response.id": resp.request_id,
            "gen_ai.response.finish_reasons": [resp.stop_reason],
            "gen_ai.usage.input_tokens": resp.input_tokens + resp.cache_read_tokens
            + resp.cache_write_tokens,
            "gen_ai.usage.output_tokens": resp.output_tokens,
            "gen_ai.usage.cache_read.input_tokens": resp.cache_read_tokens,
            "gen_ai.usage.cache_write.input_tokens": resp.cache_write_tokens,
            "chordscribe.llm.cost_usd": cost_usd(resp.model, resp.input_tokens,
                                                 resp.output_tokens, resp.cache_read_tokens,
                                                 resp.cache_write_tokens)})
        if resp.stop_reason == "refusal":
            span.set_status(Status(StatusCode.ERROR, "refusal"))
        if self.payloads is not None:
            self.payloads.attach(span, "chordscribe.payload.response", {
                "text": resp.text, "stop_reason": resp.stop_reason,
                "tool_calls": [{"id": c.id, "name": c.name, "input": c.input}
                               for c in resp.tool_calls]})

    def _record(self, request: LLMRequest, tier: str, model: str,
                resp: ProviderResponse | None, fallbacks: list[str], error: str | None = None,
                attempts: int = 1, latency: float = 0.0) -> None:
        rec = CallRecord(
            ts=datetime.now(UTC), purpose=request.purpose, provider=self.provider.name,
            tier=tier, requested_model=model, served_model=resp.model if resp else None,
            prompt=request.prompt_ref,
            input_tokens=resp.input_tokens if resp else 0,
            output_tokens=resp.output_tokens if resp else 0,
            cache_read_tokens=resp.cache_read_tokens if resp else 0,
            cache_write_tokens=resp.cache_write_tokens if resp else 0,
            cost_usd=(cost_usd(resp.model, resp.input_tokens, resp.output_tokens,
                               resp.cache_read_tokens, resp.cache_write_tokens)
                      if resp else 0.0),
            latency_s=round(latency, 3),
            attempts=attempts, fallbacks=fallbacks,
            stop_reason=resp.stop_reason if resp else None, error=error,
            request_id=resp.request_id if resp else None)
        with self._lock:
            self.records.append(rec)
            if self.ledger_path is not None:
                self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
                with self.ledger_path.open("a", encoding="utf-8") as f:
                    f.write(rec.model_dump_json() + "\n")


def make_provider(config: LLMConfig) -> Provider:
    if config.provider == "anthropic":
        from chordscribe.llm.providers.anthropic import AnthropicProvider

        return AnthropicProvider(config.timeout_s, config.server_side_fallback)
    if config.provider == "replay":
        from chordscribe.llm.providers.replay import ReplayProvider

        if config.replay_dir is None:
            raise ValueError("provider 'replay' needs agent.llm.replay_dir")
        return ReplayProvider(config.replay_dir)
    if config.provider == "heuristic":
        from chordscribe.agent.heuristic import HeuristicProvider

        return HeuristicProvider()
    raise ValueError(f"provider {config.provider!r} must be injected (tests only)")
