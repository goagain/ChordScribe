"""Replay provider: answers come from files written by an external "model" (ADR-039).

Used to simulate the LLM arms without an API: the first call for a request writes
``<key>.request.json`` (system prompt, user message, tool descriptions, output schema and a
context file for the evidence-tool CLI) and fails with a "pending" error. An external agent
(e.g. a separate Claude Code subagent with no access to the labels) answers by writing
``<key>.response.json``; the next run replays it through the normal validation and eval.

Response file::

    {"model": "...", "text": "<final JSON per the output schema>",
     "tool_log": ["segment_profile({...})", ...],
     "input_tokens": 0, "output_tokens": 0}
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from chordscribe.llm.types import LLMRequest, ProviderError, ProviderResponse


def request_key(request: LLMRequest, model: str) -> str:
    """Stable key for the conversation's first turn + model (tool turns aren't replayed:
    the external agent runs tools itself via the CLI)."""
    first = request.messages[0]["content"] if request.messages else ""
    blob = json.dumps([request.purpose, request.prompt_ref, request.system, first, model],
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class ReplayProvider:
    name = "replay"

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.context: dict[str, Any] | None = None     # set by the stage: tool context
        self.external_tool_log: list[str] = []

    def complete(self, request: LLMRequest, model: str, effort: str | None) -> ProviderResponse:
        key = f"{request.purpose}_{request_key(request, model)}_{model}"
        resp_file = self.directory / f"{key}.response.json"
        if resp_file.exists():
            data = json.loads(resp_file.read_text(encoding="utf-8"))
            self.external_tool_log = list(data.get("tool_log", []))
            text = data["text"] if isinstance(data["text"], str) else json.dumps(data["text"])
            return ProviderResponse(model=data.get("model", model), text=text, tool_calls=[],
                                    stop_reason="end_turn",
                                    assistant_content=[{"type": "text", "text": text}],
                                    input_tokens=int(data.get("input_tokens", 0)),
                                    output_tokens=int(data.get("output_tokens", 0)))
        self.directory.mkdir(parents=True, exist_ok=True)
        req_file = self.directory / f"{key}.request.json"
        context_file = None
        if self.context is not None:
            context_file = self.directory / f"{key}.context.json"
            context_file.write_text(json.dumps(self.context, indent=1),
                encoding="utf-8", newline="\n")
        req_file.write_text(json.dumps({
            "model": model, "effort": effort, "purpose": request.purpose,
            "prompt": request.prompt_ref, "system": request.system,
            "user": request.messages[0]["content"] if request.messages else "",
            "tools": [{"name": t["name"], "description": t["description"],
                       "input_schema": t["input_schema"]} for t in request.tools],
            "output_schema": request.output_schema,
            "tool_cli": (f"uv run chordscribe agent-tool {context_file} <tool> '<json args>'"
                         if context_file else None),
            "answer_file": str(resp_file),
        }, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
        raise ProviderError(f"simulation pending: answer {req_file} by writing {resp_file}",
                            retryable=False, fallback_ok=False)
