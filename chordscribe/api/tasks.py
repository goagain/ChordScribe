"""The job a worker runs (RQ `default` queue, or the inline thread)."""

from __future__ import annotations

import logging

from chordscribe.api.gpu import dispatch_gpu_stages
from chordscribe.api.jobs import DOWNLOADABLE, JobStore, build_config, summarize
from chordscribe.api.queueing import QueueBackend, make_backend
from chordscribe.api.settings import ApiSettings
from chordscribe.observability import continued_trace

log = logging.getLogger("chordscribe.api")


def run_job(job_id: str, settings: ApiSettings | None = None,
            backend: QueueBackend | None = None) -> str:
    """Run one transcription job end to end; the job record tracks progress and errors.
    Continues the trace of the HTTP request that created the job (ADR-044)."""
    settings = settings or ApiSettings.from_env()
    store = JobStore(settings.storage_root)
    job = store.get(job_id)
    with continued_trace(job.trace_carrier, "worker.job",
                         **{"chordscribe.job.id": job_id, "chordscribe.source.name":
                            job.filename}):
        store.update(job_id, status="running", phase="starting")
        try:
            from chordscribe.pipeline.runner import run_pipeline

            cfg = build_config(settings, job.options)
            source = settings.storage_root / job.upload_path
            route = None
            if settings.gpu_dispatch and cfg.separate.backend == "demucs":
                backend = backend or make_backend(settings)
                if backend.supports_remote:
                    store.update(job_id, phase="gpu stages")
                    route = dispatch_gpu_stages(backend, source, cfg,
                                                settings.gpu_pickup_timeout_s)
            store.update(job_id, phase="pipeline", gpu_route=route)
            out_dir = store.job_dir(job_id) / "out"
            result = run_pipeline(source, cfg, out_dir=out_dir)
            files = [n for n in DOWNLOADABLE if (out_dir / n).exists()]
            store.update(job_id, status="done", phase="done", files=files,
                         summary=summarize(result))
            return "done"
        except Exception as e:
            store.update(job_id, status="failed", phase="failed",
                         error=f"{type(e).__name__}: {e}")
            raise
