"""RQ worker entry point: ``python -m chordscribe.api.worker --queues default``.

NAS: ``default`` (orchestration + CPU stages) and ``cpu_fallback``; desktop: ``gpu`` only
(deploy/, ADR-013). Tracing is configured from the environment (CHORDSCRIBE_TRACING).
"""

from __future__ import annotations

import argparse
import logging
import os


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ChordScribe RQ worker")
    parser.add_argument("--queues", nargs="+", default=["default"])
    parser.add_argument("--name", default=None)
    parser.add_argument("--burst", action="store_true", help="exit when the queues are empty")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")
    from redis import Redis
    from rq import Queue, SimpleWorker, Worker
    from rq.timeouts import TimerDeathPenalty

    from chordscribe.api.settings import ApiSettings
    from chordscribe.observability import setup_tracing, shutdown_tracing

    setup_tracing()
    settings = ApiSettings.from_env()
    redis = Redis.from_url(settings.redis_url)
    queues = [Queue(q, connection=redis) for q in args.queues]
    # Windows has no fork() or SIGALRM: run jobs in-process with timer-based timeouts.
    worker_class = SimpleWorker if os.name == "nt" else Worker
    worker = worker_class(queues, connection=redis, name=args.name)
    if os.name == "nt":
        worker.death_penalty_class = TimerDeathPenalty
    try:
        worker.work(burst=args.burst)
    finally:
        shutdown_tracing()


if __name__ == "__main__":
    main()
