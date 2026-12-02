"""Anthropic Messages API provider (official SDK).

Request shape for current models (ADR-033): strict tools with ``tool_choice`` auto (forced
tool choice returns 400 on Opus/Sonnet 5.5), structured output via
``output_config.format``, depth via ``output_config.effort`` (thinking can't be disabled on
Opus 5.5), top-level ``cache_control`` so the stable tools+system prefix is cached across
agent-loop turns, and the server-side refusal fallback on models that support it.
"""

from __future__ import annotations

from typing import Any

from chordscribe.llm.types import LLMRequest, ProviderError, ProviderResponse, ToolCall

SERVER_FALLBACK_BETA = "server-side-fallback-2026-07-01"
SERVER_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5",
                          "claude-fable-5-2"}


def build_kwargs(request: LLMRequest, model: str, effort: str | None,
                 server_side_fallback: bool) -> tuple[bool, dict[str, Any]]:
    """Pure: (use_beta_endpoint, kwargs for messages.create)."""
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": request.max_tokens,
        "system": request.system,
        "messages": request.messages,
        "cache_control": {"type": "ephemeral"},
    }
    if request.tools:
        kwargs["tools"] = [{**t, "strict": True} for t in request.tools]
    output_config: dict[str, Any] = {}
    if effort:
        output_config["effort"] = effort
    if request.output_schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": request.output_schema}
    if output_config:
        kwargs["output_config"] = output_config
    use_beta = server_side_fallback and model in SERVER_FALLBACK_MODELS
    if use_beta:
        kwargs["betas"] = [SERVER_FALLBACK_BETA]
        kwargs["fallbacks"] = "default"
    return use_beta, kwargs


def parse_response(resp: Any) -> ProviderResponse:
    """SDK message -> ProviderResponse. Assistant content is kept verbatim for replay
    (thinking and fallback blocks included)."""
    text_parts: list[str] = []
    calls: list[ToolCall] = []
    for block in resp.content:
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "tool_use":
            calls.append(ToolCall(id=block.id, name=block.name, input=dict(block.input)))
    usage = resp.usage
    return ProviderResponse(
        model=resp.model,
        text="".join(text_parts),
        tool_calls=calls,
        stop_reason=resp.stop_reason or "",
        assistant_content=[b.model_dump(exclude_none=True) for b in resp.content],
        input_tokens=getattr(usage, "input_tokens", 0) or 0,
        output_tokens=getattr(usage, "output_tokens", 0) or 0,
        cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
        request_id=getattr(resp, "_request_id", None),
    )


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, timeout_s: float = 120.0, server_side_fallback: bool = True) -> None:
        import anthropic

        # Credentials resolve from the environment / `ant auth login` profile.
        # max_retries=0: the gateway owns retry policy, so retries aren't multiplied.
        self._anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=0, timeout=timeout_s)
        self.server_side_fallback = server_side_fallback

    def complete(self, request: LLMRequest, model: str, effort: str | None) -> ProviderResponse:
        a = self._anthropic
        use_beta, kwargs = build_kwargs(request, model, effort, self.server_side_fallback)
        create = self.client.beta.messages.create if use_beta else self.client.messages.create
        try:
            resp = create(**kwargs)
        except a.APIConnectionError as e:          # includes APITimeoutError
            raise ProviderError(f"connection: {e}", retryable=True) from e
        except a.APIStatusError as e:
            status = e.status_code
            retry_after = e.response.headers.get("retry-after") if e.response is not None \
                else None
            retryable = status == 429 or status >= 500
            raise ProviderError(
                f"HTTP {status}: {e.message}", retryable=retryable, status=status,
                retry_after=float(retry_after) if retry_after else None,
                # 404 = model unavailable: try the next model. Other 4xx = our request.
                fallback_ok=retryable or status == 404) from e
        except a.AnthropicError as e:              # e.g. no credentials configured
            raise ProviderError(f"{type(e).__name__}: {e}", retryable=False,
                                fallback_ok=False) from e
        return parse_response(resp)
