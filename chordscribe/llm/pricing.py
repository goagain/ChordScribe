"""Per-model prices in USD per million tokens (ADR-034).

Source: Anthropic first-party API price list as cached on 2026-11-03. Verify against the live
pricing page before quoting costs externally. Cache writes are billed at 1.25x input.
"""

from __future__ import annotations

import logging

log = logging.getLogger("chordscribe.llm")

PRICES_AS_OF = "2026-11-03"
CACHE_WRITE_MULTIPLIER = 1.25

# model: (input, output, cache_read). Cache-read prices for Opus 5.5, Sonnet 5.5 and Fable 5.2
# are published; the others are assumed at the usual 10% of input.
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-opus-5": (5.00, 25.00, 0.50),
    "claude-sonnet-5": (2.00, 10.00, 0.20),
    "claude-fable-5-2": (8.00, 40.00, 0.20),
}
FREE_MODELS = {"heuristic-v1", "heuristic-v2", "scripted"}


def cost_usd(model: str, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0,
             cache_write_tokens: int = 0) -> float | None:
    """Cost of one call, or None for an unknown model (never guess a price)."""
    if model in FREE_MODELS:
        return 0.0
    if model not in PRICES:
        log.warning("No price for model %r; cost recorded as unknown", model)
        return None
    inp, out, cache_read = PRICES[model]
    total = (input_tokens * inp + output_tokens * out + cache_read_tokens * cache_read
             + cache_write_tokens * inp * CACHE_WRITE_MULTIPLIER) / 1_000_000
    return round(total, 6)
