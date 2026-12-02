"""Phase 4: LLM gateway (retries, fallback, rate limits, cost), provider request shape,
prompt versioning."""

import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from chordscribe.config import LLMConfig, LLMTierConfig
from chordscribe.llm.gateway import Gateway
from chordscribe.llm.pricing import cost_usd
from chordscribe.llm.prompts import lock_problems, parse_prompt, write_lock
from chordscribe.llm.providers.anthropic import build_kwargs, parse_response
from chordscribe.llm.providers.scripted import ScriptedProvider, text_response
from chordscribe.llm.ratelimit import RateLimiter
from chordscribe.llm.types import CallRecord, GatewayError, LLMRequest, LLMUsage, ProviderError


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


def _cfg(**kw: object) -> LLMConfig:
    base = {"provider": "scripted", "max_retries": 2, "backoff_base_s": 1.0,
            "cheap": LLMTierConfig(models=["m-cheap", "m-backup"]),
            "strong": LLMTierConfig(models=["m-strong"])}
    return LLMConfig.model_validate({**base, **kw})


def _req() -> LLMRequest:
    return LLMRequest(purpose="test", system="s", messages=[{"role": "user", "content": "hi"}],
                      prompt_ref="p@v1#abc")


def _gw(provider: ScriptedProvider, tmp_path: Path | None = None, **kw: object
        ) -> tuple[Gateway, FakeClock]:
    clock = FakeClock()
    gw = Gateway(_cfg(**kw), provider, ledger_path=tmp_path / "ledger.jsonl" if tmp_path else None,
                 clock=clock, sleep=clock.sleep, rng=random.Random(0))
    return gw, clock


# ---------------------------------------------------------------- gateway
def test_retries_retryable_errors_with_backoff(tmp_path: Path) -> None:
    prov = ScriptedProvider([ProviderError("429", retryable=True, status=429, retry_after=3.0),
                             ProviderError("500", retryable=True, status=500),
                             text_response("ok", model="m-cheap")])
    gw, clock = _gw(prov, tmp_path)
    resp = gw.complete(_req(), "cheap")
    assert resp.text == "ok" and resp.attempts == 3 and resp.fallbacks == []
    assert clock.slept[0] >= 3.0                    # retry-after honoured
    assert len(clock.slept) == 2
    rec = json.loads((tmp_path / "ledger.jsonl").read_text(encoding="utf-8").strip())
    assert rec["attempts"] == 3 and rec["prompt"] == "p@v1#abc" and rec["error"] is None


def test_falls_back_to_next_model_after_retries_exhausted() -> None:
    err = ProviderError("overloaded", retryable=True, status=529)
    prov = ScriptedProvider([err, err, err, text_response("from backup", model="m-backup")])
    gw, _ = _gw(prov)
    resp = gw.complete(_req(), "cheap")
    assert resp.model == "m-backup" and resp.fallbacks == ["m-cheap"]
    assert [m for m, _ in prov.requests] == ["m-cheap"] * 3 + ["m-backup"]
    assert gw.usage().failed_calls == 1 and gw.usage().calls == 2


def test_bad_request_fails_fast_without_fallback() -> None:
    prov = ScriptedProvider([ProviderError("HTTP 400", retryable=False, status=400,
                                           fallback_ok=False)])
    gw, _ = _gw(prov)
    with pytest.raises(GatewayError):
        gw.complete(_req(), "cheap")
    assert len(prov.requests) == 1


def test_refusal_moves_to_next_model() -> None:
    refused = text_response("", model="m-cheap")
    refused.stop_reason = "refusal"
    prov = ScriptedProvider([refused, text_response("answer", model="m-backup")])
    gw, _ = _gw(prov)
    assert gw.complete(_req(), "cheap").text == "answer"


def test_all_models_failing_raises() -> None:
    err = ProviderError("down", retryable=True, status=503)
    gw, _ = _gw(ScriptedProvider([err] * 3), max_retries=0)
    with pytest.raises(GatewayError, match="all models failed"):
        gw.complete(_req(), "cheap")


def test_rate_limiter_waits_when_bucket_empty() -> None:
    clock = FakeClock()
    lim = RateLimiter(requests_per_minute=2, input_tokens_per_minute=1e9, clock=clock,
                      sleep=clock.sleep)
    assert lim.acquire("m", 10) == 0.0 and lim.acquire("m", 10) == 0.0
    waited = lim.acquire("m", 10)                    # third request in the same minute
    assert waited == pytest.approx(30.0, rel=0.01)   # 2 rpm -> one token every 30 s


def test_rate_limiter_token_budget_and_settle() -> None:
    clock = FakeClock()
    lim = RateLimiter(requests_per_minute=1e9, input_tokens_per_minute=600, clock=clock,
                      sleep=clock.sleep)
    lim.acquire("m", 600)
    lim.settle("m", 600, 300)                        # used fewer tokens than estimated: refund
    assert lim.acquire("m", 300) == 0.0
    assert lim.acquire("m", 60) == pytest.approx(6.0, rel=0.01)


def test_cost_accounting() -> None:
    assert cost_usd("claude-opus-5-5", 1_000_000, 100_000) == pytest.approx(4.0 + 2.0)
    assert cost_usd("claude-haiku-5-5", 10_000, 1_000) == pytest.approx(0.0015)
    assert cost_usd("claude-opus-5-5", 0, 0, cache_write_tokens=1_000_000) == pytest.approx(5.0)
    assert cost_usd("heuristic-v1", 10**6, 10**6) == 0.0
    assert cost_usd("some-unknown-model", 10, 10) is None


def test_usage_total_unknown_if_any_price_unknown() -> None:
    def rec(model: str, cost: float | None) -> CallRecord:
        return CallRecord(ts="2026-12-01T00:00:00Z", purpose="p", provider="x",  # type: ignore[arg-type]
                          tier="cheap", requested_model=model, served_model=model, prompt=None,
                          cost_usd=cost)
    assert LLMUsage.from_records("x", [rec("a", 0.1), rec("b", 0.2)]).cost_usd == 0.3
    assert LLMUsage.from_records("x", [rec("a", 0.1), rec("b", None)]).cost_usd is None


# ---------------------------------------------------------------- anthropic request shape
def test_anthropic_request_shape_for_current_models() -> None:
    req = LLMRequest(purpose="r", system="sys", messages=[{"role": "user", "content": "x"}],
                     tools=[{"name": "t", "description": "d",
                             "input_schema": {"type": "object", "properties": {},
                                              "required": [], "additionalProperties": False}}],
                     output_schema={"type": "object"})
    use_beta, kw = build_kwargs(req, "claude-opus-5-5", "high", server_side_fallback=True)
    assert use_beta and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["fallbacks"] == "default"
    assert kw["tools"][0]["strict"] is True
    assert "tool_choice" not in kw                    # forced tool choice 400s on Opus 5.5
    assert kw["output_config"] == {"effort": "high",
                                   "format": {"type": "json_schema", "schema": {"type": "object"}}}
    assert kw["cache_control"] == {"type": "ephemeral"}
    assert "thinking" not in kw                       # can't be disabled; effort controls it
    use_beta, kw = build_kwargs(req, "claude-haiku-5-5", None, server_side_fallback=True)
    assert not use_beta and "fallbacks" not in kw     # no server-side fallback for Haiku


def test_anthropic_response_parsing() -> None:
    def block(**kw: object) -> SimpleNamespace:
        return SimpleNamespace(**kw, model_dump=lambda exclude_none=True, _kw=kw: dict(_kw))
    resp = SimpleNamespace(
        model="claude-opus-5-5", stop_reason="tool_use", _request_id="req_1",
        content=[block(type="thinking", thinking="", signature="sig"),
                 block(type="text", text="Let me check."),
                 block(type="tool_use", id="toolu_1", name="key_scores", input={})],
        usage=SimpleNamespace(input_tokens=1200, output_tokens=80,
                              cache_read_input_tokens=1000, cache_creation_input_tokens=0))
    out = parse_response(resp)
    assert out.text == "Let me check." and out.tool_calls[0].name == "key_scores"
    assert out.assistant_content[0]["type"] == "thinking"     # replayed unchanged
    assert out.cache_read_tokens == 1000 and out.request_id == "req_1"


# ---------------------------------------------------------------- prompt versioning
PROMPT = """---
id: demo
version: {v}
description: d
---
<system>
Be {tone}.
</system>
<user>
Hello $name.
</user>
"""


def test_prompt_parse_render_and_ref() -> None:
    p = parse_prompt(PROMPT.format(v=1, tone="brief"))
    assert p.render_user(name="Ana") == "Hello Ana."
    assert p.ref.startswith("demo@v1#")
    with pytest.raises(KeyError):
        p.render_user()                                # missing variable is an error


def test_prompt_lock_detects_edit_without_version_bump(tmp_path: Path) -> None:
    d = tmp_path / "prompts"
    d.mkdir()
    (d / "demo.md").write_text(PROMPT.format(v=1, tone="brief"), encoding="utf-8")
    lock = d / "prompts.lock.json"
    write_lock(d, lock)
    assert lock_problems(d, lock) == []
    (d / "demo.md").write_text(PROMPT.format(v=1, tone="verbose"), encoding="utf-8")
    assert "bump the version" in lock_problems(d, lock)[0]
    (d / "demo.md").write_text(PROMPT.format(v=2, tone="verbose"), encoding="utf-8")
    assert "not locked" in lock_problems(d, lock)[0]


def test_repository_prompts_are_locked() -> None:
    """The guard the ADR promises: committed prompts match prompts.lock.json."""
    assert lock_problems() == []
