"""Client-side rate limiting: token buckets per model for requests and input tokens (ADR-033)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class TokenBucket:
    capacity: float
    refill_per_s: float
    tokens: float = -1.0
    last: float | None = None          # None until first use (a clock may start at 0)

    def __post_init__(self) -> None:
        if self.tokens < 0:
            self.tokens = self.capacity

    def _refill(self, now: float) -> None:
        if self.last is not None:
            self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.refill_per_s)
        self.last = now

    def wait_time(self, amount: float, now: float) -> float:
        """Seconds until ``amount`` is available (0 if now). Does not consume."""
        self._refill(now)
        amount = min(amount, self.capacity)            # a huge request can't wait forever
        return 0.0 if self.tokens >= amount else (amount - self.tokens) / self.refill_per_s

    def take(self, amount: float) -> None:
        self.tokens -= min(amount, self.capacity)

    def adjust(self, delta: float) -> None:
        """Charge (delta > 0) or refund (delta < 0) after the real usage is known."""
        self.tokens = min(self.capacity, self.tokens - delta)


@dataclass
class RateLimiter:
    requests_per_minute: float
    input_tokens_per_minute: float
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _buckets: dict[str, tuple[TokenBucket, TokenBucket]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def _for(self, model: str) -> tuple[TokenBucket, TokenBucket]:
        if model not in self._buckets:
            self._buckets[model] = (
                TokenBucket(self.requests_per_minute, self.requests_per_minute / 60.0),
                TokenBucket(self.input_tokens_per_minute, self.input_tokens_per_minute / 60.0))
        return self._buckets[model]

    def acquire(self, model: str, estimated_tokens: int) -> float:
        """Block until a request slot and ``estimated_tokens`` are free; returns seconds waited."""
        waited = 0.0
        while True:
            with self._lock:
                req, tok = self._for(model)
                now = self.clock()
                wait = max(req.wait_time(1, now), tok.wait_time(estimated_tokens, now))
                if wait <= 0:
                    req.take(1)
                    tok.take(estimated_tokens)
                    return waited
            self.sleep(wait)
            waited += wait

    def settle(self, model: str, estimated_tokens: int, actual_tokens: int) -> None:
        with self._lock:
            self._for(model)[1].adjust(actual_tokens - estimated_tokens)
