"""Content-addressed store for prompts, outputs and tool payloads (ADR-043).

Spans reference payloads by relative path (``payloads/ab/abcd....json``) instead of carrying
them as attributes. Nothing is written unless the span is recording (tracing on).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from opentelemetry.trace import Span


class PayloadStore:
    def __init__(self, root: Path) -> None:
        self.root = root                      # the cache root; payloads go in root/payloads

    def put(self, obj: Any) -> str:
        blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        sha = hashlib.sha256(blob).hexdigest()
        rel = f"payloads/{sha[:2]}/{sha}.json"
        path = self.root / rel
        if not path.exists():                 # identical payloads dedupe
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
        return rel

    def attach(self, span: Span, attribute: str, obj: Any) -> None:
        """Store ``obj`` and reference it on the span — only if the span is recording."""
        if span.is_recording():
            span.set_attribute(attribute, self.put(obj))
