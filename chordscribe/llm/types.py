"""Provider-neutral request/response types for the LLM gateway (ADR-033/034)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Protocol

from chordscribe.pipeline.models import Contract, LLMUsage  # noqa: F401  (re-export)

Tier = Literal["cheap", "strong"]


@dataclass
class LLMRequest:
    purpose: str                                  # "chord_review", "explain_harmony", ...
    system: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = field(default_factory=list)
    output_schema: dict[str, Any] | None = None   # structured output (JSON schema)
    max_tokens: int = 16000
    prompt_ref: str | None = None                 # "id@version#hash" (ADR-035)


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class ProviderResponse:
    model: str                                    # model that actually served the call
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str                              # end_turn | tool_use | max_tokens | refusal ...
    assistant_content: list[dict[str, Any]]       # append back to messages unchanged
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    request_id: str | None = None


@dataclass
class LLMResponse(ProviderResponse):
    requested_model: str = ""
    tier: str = ""
    cost_usd: float | None = None
    latency_s: float = 0.0
    attempts: int = 1
    fallbacks: list[str] = field(default_factory=list)   # models tried before this one


class ProviderError(Exception):
    """A provider call failed. ``retryable`` = worth retrying the same model."""

    def __init__(self, message: str, *, retryable: bool, status: int | None = None,
                 retry_after: float | None = None, fallback_ok: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status
        self.retry_after = retry_after
        self.fallback_ok = fallback_ok      # False for errors in *our* request (400 bad schema)


class GatewayError(RuntimeError):
    """Every model in the chain failed."""


class Provider(Protocol):
    name: str

    def complete(self, request: LLMRequest, model: str, effort: str | None) -> ProviderResponse: ...


class CallRecord(Contract):
    """One gateway call, as written to the JSONL ledger (ADR-034)."""

    ts: datetime
    purpose: str
    provider: str
    tier: str
    requested_model: str
    served_model: str | None
    prompt: str | None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = None
    latency_s: float = 0.0
    attempts: int = 1
    fallbacks: list[str] = []
    stop_reason: str | None = None
    error: str | None = None
    request_id: str | None = None
