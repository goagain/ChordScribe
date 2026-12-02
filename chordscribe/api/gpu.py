"""GPU stages via cache warming, with the pickup-timeout CPU fallback (ADR-015, ADR-047)."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from chordscribe.api.queueing import CANCELED, FAILED, FINISHED, QUEUED, QueueBackend
from chordscribe.config import PipelineConfig
from chordscribe.observability import continued_trace, current_span, inject_context

log = logging.getLogger("chordscribe.api")
POLL_S = 0.5


def warm_gpu_stages(source_path: str, config_json: dict[str, Any], carrier: dict[str, str],
                    device: str) -> str:
    """Runs on a `gpu` or `cpu_fallback` worker: compute extract + separate into the shared
    cache. The orchestrator's pipeline then gets cache hits for them."""
    from chordscribe.pipeline.audio_io import sha256_file
    from chordscribe.pipeline.base import Storage
    from chordscribe.pipeline.extract import ExtractStage
    from chordscribe.pipeline.models import ExtractInput, FileRef, SeparateInput
    from chordscribe.pipeline.runner import StageRunner
    from chordscribe.pipeline.separate import SeparateStage

    with continued_trace(carrier, "worker.gpu_stages", **{"chordscribe.device": device}):
        cfg = PipelineConfig.model_validate(config_json)
        source = Path(source_path)
        runner = StageRunner(storage=Storage(cfg.cache_dir), device=device)
        audio = runner.run(ExtractStage(cfg.extract),
                           ExtractInput(source=FileRef(path=str(source.resolve()),
                                                       sha256=sha256_file(source))))
        runner.run(SeparateStage(cfg.separate), SeparateInput(audio=audio))
        return device


def _wait(handle: Any, sleep: Callable[[float], None]) -> str:
    while (status := handle.status()) not in (FINISHED, FAILED, CANCELED):
        sleep(POLL_S)
    return status


def dispatch_gpu_stages(backend: QueueBackend, source: Path, config: PipelineConfig,
                        pickup_timeout_s: float,
                        clock: Callable[[], float] = time.monotonic,
                        sleep: Callable[[float], None] = time.sleep) -> str:
    """Get the GPU stages computed (GPU worker preferred) and say where they ran.

    1. No live GPU worker -> straight to `cpu_fallback`.
    2. Enqueue on `gpu`; if still queued after the pickup timeout, cancel and fall back.
       If a GPU worker already started it, wait for it — never run the work twice.
    3. A failed GPU job (OOM, driver) falls back once to CPU; a failed CPU job raises.
    """
    carrier = inject_context()
    args = (str(source), config.model_dump(mode="json"), carrier)
    span = current_span()

    def fallback(reason: str) -> str:
        log.warning("GPU stages -> CPU fallback (%s)", reason)
        span.add_event("gpu_fallback", {"reason": reason})
        handle = backend.enqueue_stage("cpu_fallback", warm_gpu_stages, *args, "cpu")
        if _wait(handle, sleep) != FINISHED:
            raise RuntimeError(f"GPU stages failed on the CPU fallback too ({reason})")
        return f"cpu_fallback ({reason})"

    if backend.live_workers("gpu") == 0:
        route = fallback("no gpu worker online")
    else:
        handle = backend.enqueue_stage("gpu", warm_gpu_stages, *args, "cuda")
        deadline = clock() + pickup_timeout_s
        while handle.status() == QUEUED and clock() < deadline:
            sleep(POLL_S)
        if handle.status() == QUEUED and handle.cancel():
            route = fallback(f"gpu pickup timeout {pickup_timeout_s:.0f}s")
        else:
            final = _wait(handle, sleep)
            route = "gpu" if final == FINISHED else fallback(f"gpu job {final}")
    span.set_attribute("chordscribe.gpu.route", route)
    return route
