"""Scripted provider for tests: replays a queue of responses or errors, records requests."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from chordscribe.llm.types import LLMRequest, ProviderError, ProviderResponse, ToolCall

Step = ProviderResponse | ProviderError | Callable[[LLMRequest, str], ProviderResponse]


def text_response(text: str | dict[str, Any], model: str = "scripted",
                  input_tokens: int = 100, output_tokens: int = 50) -> ProviderResponse:
    body = text if isinstance(text, str) else json.dumps(text)
    return ProviderResponse(model=model, text=body, tool_calls=[], stop_reason="end_turn",
                            assistant_content=[{"type": "text", "text": body}],
                            input_tokens=input_tokens, output_tokens=output_tokens)


def tool_response(calls: list[tuple[str, dict[str, Any]]], model: str = "scripted"
                  ) -> ProviderResponse:
    tcs = [ToolCall(id=f"toolu_{i}", name=n, input=inp) for i, (n, inp) in enumerate(calls)]
    return ProviderResponse(
        model=model, text="", tool_calls=tcs, stop_reason="tool_use",
        assistant_content=[{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input}
                           for c in tcs],
        input_tokens=100, output_tokens=20)


@dataclass
class ScriptedProvider:
    steps: list[Step] = field(default_factory=list)
    name: str = "scripted"
    requests: list[tuple[str, LLMRequest]] = field(default_factory=list)

    def complete(self, request: LLMRequest, model: str, effort: str | None) -> ProviderResponse:
        self.requests.append((model, request))
        if not self.steps:
            raise AssertionError("ScriptedProvider ran out of scripted steps")
        step = self.steps.pop(0)
        if isinstance(step, ProviderError):
            raise step
        if callable(step) and not isinstance(step, ProviderResponse):
            return step(request, model)
        return step
