"""Queue backends: ``inline`` (background thread) and ``rq`` (Redis) — ADR-046.

The orchestrating job goes to the ``default`` queue; GPU-stage warming goes to ``gpu`` or
``cpu_fallback`` (ADR-047). Handles expose just what the fallback logic needs.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

from chordscribe.api.settings import ApiSettings

log = logging.getLogger("chordscribe.api")

# Normalised states used by the dispatcher.
QUEUED, STARTED, FINISHED, FAILED, CANCELED = "queued", "started", "finished", "failed", "canceled"


class JobHandle(Protocol):
    def status(self) -> str: ...
    def cancel(self) -> bool: ...


class QueueBackend(Protocol):
    supports_remote: bool

    def submit_job(self, job_id: str) -> None: ...
    def enqueue_stage(self, queue: str, func: Callable[..., Any], *args: Any) -> JobHandle: ...
    def live_workers(self, queue: str) -> int: ...


class InlineBackend:
    """Runs jobs one at a time in a background thread of the API process (no Redis)."""

    supports_remote = False

    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chordscribe-job")

    def submit_job(self, job_id: str) -> None:
        from chordscribe.api.tasks import run_job

        def run() -> None:
            try:
                run_job(job_id, self.settings, self)
            except Exception:  # the job record already says "failed"
                log.exception("job %s failed", job_id)

        self.executor.submit(run)

    def enqueue_stage(self, queue: str, func: Callable[..., Any], *args: Any) -> JobHandle:
        raise RuntimeError("inline mode has no remote queues")

    def live_workers(self, queue: str) -> int:
        return 0


class _RQHandle:
    def __init__(self, job: Any) -> None:
        self.job = job

    def status(self) -> str:
        value = self.job.get_status(refresh=True)
        value = getattr(value, "value", value)
        return {"started": STARTED, "finished": FINISHED, "failed": FAILED,
                "stopped": FAILED, "canceled": CANCELED}.get(value, QUEUED)

    def cancel(self) -> bool:
        """Cancel only if still queued; True if it is now canceled (never runs)."""
        if self.status() != QUEUED:
            return False
        self.job.cancel()
        return self.status() == CANCELED


class RQBackend:
    supports_remote = True

    def __init__(self, settings: ApiSettings) -> None:
        from redis import Redis

        self.settings = settings
        self.redis = Redis.from_url(settings.redis_url)

    def _queue(self, name: str) -> Any:
        from rq import Queue

        return Queue(name, connection=self.redis)

    def submit_job(self, job_id: str) -> None:
        from chordscribe.api.tasks import run_job

        self._queue("default").enqueue_call(run_job, args=(job_id,),
                                            timeout=self.settings.job_timeout_s,
                                            description=f"chordscribe job {job_id}")

    def enqueue_stage(self, queue: str, func: Callable[..., Any], *args: Any) -> JobHandle:
        job = self._queue(queue).enqueue_call(func, args=args,
                                              timeout=self.settings.job_timeout_s)
        return _RQHandle(job)

    def live_workers(self, queue: str) -> int:
        from rq import Worker

        return len(Worker.all(connection=self.redis, queue=self._queue(queue)))


def make_backend(settings: ApiSettings) -> QueueBackend:
    return RQBackend(settings) if settings.queue_mode == "rq" else InlineBackend(settings)
