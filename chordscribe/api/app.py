"""FastAPI app: transcription jobs + eval-review endpoints + the built dashboard (ADR-046/048).

Run: ``uv run uvicorn chordscribe.api.app:app --reload`` (inline mode, no Redis needed).
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from chordscribe.api.jobs import (
    DOWNLOADABLE,
    JobOptions,
    JobRecord,
    JobStore,
    new_job_id,
)
from chordscribe.api.queueing import QueueBackend, make_backend
from chordscribe.api.settings import ApiSettings
from chordscribe.observability import inject_context, set_attributes, setup_tracing, tracer

log = logging.getLogger("chordscribe.api")
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".mp4", ".mkv",
                      ".webm", ".mov", ".ts"}


# --------------------------------------------------------------------------- app factory
def create_app(settings: ApiSettings | None = None,
               backend: QueueBackend | None = None) -> FastAPI:
    settings = settings or ApiSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_tracing()                      # no-op unless CHORDSCRIBE_TRACING is set
        app.state.settings = settings
        app.state.store = JobStore(settings.storage_root)
        app.state.backend = backend or make_backend(settings)
        yield

    app = FastAPI(title="ChordScribe", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                       allow_methods=["*"], allow_headers=["*"])
    app.include_router(jobs_router)
    app.include_router(evals_router)
    if settings.dashboard_dir.is_dir():      # production: one container serves the UI too
        app.mount("/", StaticFiles(directory=settings.dashboard_dir, html=True),
                  name="dashboard")
    return app


def _state(request: Request) -> tuple[ApiSettings, JobStore, QueueBackend]:
    s = request.app.state
    return s.settings, s.store, s.backend


# --------------------------------------------------------------------------- jobs
jobs_router = APIRouter(prefix="/api")


@jobs_router.get("/health")
def health(request: Request) -> dict[str, Any]:
    settings, _, backend = _state(request)
    return {"status": "ok", "queue": settings.queue_mode,
            "gpu_workers": backend.live_workers("gpu") if backend.supports_remote else None}


async def _save_upload(file: UploadFile, settings: ApiSettings) -> tuple[Path, str]:
    """Stream to disk with a size cap, hashing as we go; content-addressed final name."""
    uploads = settings.storage_root / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    ext = Path(file.filename or "").suffix.lower()
    tmp = uploads / f".{uuid.uuid4().hex}.part"
    sha, size, limit = hashlib.sha256(), 0, settings.max_upload_mb * 1024 * 1024
    try:
        with tmp.open("wb") as out:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"upload larger than {settings.max_upload_mb:.0f} MB")
                sha.update(chunk)
                out.write(chunk)
        final = uploads / f"{sha.hexdigest()}{ext}"
        if final.exists():
            tmp.unlink()
        else:
            tmp.replace(final)
        return final, sha.hexdigest()
    finally:
        tmp.unlink(missing_ok=True)


@jobs_router.post("/jobs", status_code=202)
async def create_job(request: Request, file: Annotated[UploadFile, File()],
                     options: Annotated[str, Form()] = "{}") -> JobRecord:
    """Upload a clip (audio or video) and queue a transcription. ``options`` is JSON
    (JobOptions). Clips longer than the limit are rejected unless ``start_s`` picks a
    window that fits (ADR-005)."""
    settings, store, backend = _state(request)
    try:
        opts = JobOptions.model_validate_json(options)
    except ValueError as e:
        raise HTTPException(422, f"invalid options: {e}") from e
    if Path(file.filename or "").suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(415, f"unsupported file type; allowed: {sorted(ALLOWED_EXTENSIONS)}")

    with tracer().start_as_current_span("api.create_job") as span:
        path, sha = await _save_upload(file, settings)
        from chordscribe.pipeline.extract import probe_duration

        duration = probe_duration(path)
        if duration is None:
            raise HTTPException(422, "could not read the media file")
        if duration - opts.start_s > settings.max_duration_s + 0.5:
            raise HTTPException(413, f"clip is {duration:.0f} s; the limit is "
                                     f"{settings.max_duration_s:.0f} s. Trim it, or set "
                                     "start_s and the first "
                                     f"{settings.max_duration_s:.0f} s after it are used.")
        now = datetime.now(UTC)
        job = JobRecord(id=new_job_id(), created_at=now, updated_at=now,
                        filename=Path(file.filename or "upload").name, sha256=sha,
                        upload_path=path.relative_to(settings.storage_root).as_posix(),
                        duration_s=round(duration, 2), options=opts,
                        trace_carrier=inject_context())
        set_attributes(span, {"chordscribe.job.id": job.id, "chordscribe.source.sha256": sha,
                              "chordscribe.source.duration_s": duration})
        store.save(job)
        backend.submit_job(job.id)
    return job


@jobs_router.get("/jobs")
def list_jobs(request: Request, limit: int = 50) -> list[JobRecord]:
    return _state(request)[1].list(limit)


@jobs_router.get("/jobs/{job_id}")
def get_job(request: Request, job_id: str) -> JobRecord:
    try:
        return _state(request)[1].get(job_id)
    except KeyError as e:
        raise HTTPException(404, "no such job") from e


@jobs_router.get("/jobs/{job_id}/files/{name}")
def download(request: Request, job_id: str, name: str) -> FileResponse:
    if name not in DOWNLOADABLE:                 # allow-list: no path traversal possible
        raise HTTPException(404, "no such file")
    try:
        path = _state(request)[1].job_dir(job_id) / "out" / name
    except KeyError as e:
        raise HTTPException(404, "no such job") from e
    if not path.exists():
        raise HTTPException(404, "file not produced (yet)")
    return FileResponse(path, filename=name)


# --------------------------------------------------------------------------- evals
evals_router = APIRouter(prefix="/api/evals")
HEADLINE = ("chord_root", "chord_majmin", "chord_majmin_inv", "key_weighted", "beat_f",
            "melody_onset_f1")


def _conn(request: Request) -> Any:
    from chordscribe.evals.store import connect

    return connect(_state(request)[0].eval_history)


def _run(request: Request, run_id: str) -> Any:
    from chordscribe.evals.store import load_run

    with _conn(request) as conn:
        try:
            return load_run(conn, run_id)
        except KeyError as e:
            raise HTTPException(404, "no such run") from e


@evals_router.get("/runs")
def list_runs(request: Request, limit: int = 50) -> list[dict[str, Any]]:
    from chordscribe.evals.store import list_runs as _list

    out = []
    with _conn(request) as conn:
        for run_id, *_ in _list(conn, limit):
            run = _run(request, run_id)
            summary = run.summary.get("all", {})
            out.append({"run_id": run.run_id, "name": run.name,
                        "created_at": run.created_at, "git_sha": run.git_sha,
                        "git_dirty": run.git_dirty, "config_hash": run.config_hash,
                        "dataset_hash": run.dataset_hash, "portable": run.portable,
                        "items": sum(r.skipped is None for r in run.items),
                        "metrics": {m: (summary.get(m).mean if summary.get(m) else None)
                                    for m in HEADLINE}})
    return out


@evals_router.get("/runs/{run_id}")
def get_run(request: Request, run_id: str) -> Any:
    return _run(request, run_id)


@evals_router.get("/compare")
def compare_runs(request: Request, a: str, b: str) -> dict[str, Any]:
    """Paired comparison B vs A over all items (gold and silver) — ablations, ADR-038."""
    from chordscribe.evals.gate import GatePolicy, compare

    run_a, run_b = _run(request, a), _run(request, b)
    policy = GatePolicy(label_quality=["gold", "silver"])
    result = compare(run_b, run_a, policy, allow_config_change=True)
    items = []
    for item in sorted({r.id for r in run_a.items} | {r.id for r in run_b.items}):
        ma: dict[str, float | None] = next((r.metrics for r in run_a.items if r.id == item), {})
        mb: dict[str, float | None] = next((r.metrics for r in run_b.items if r.id == item), {})
        items.append({"id": item, "a": {m: ma.get(m) for m in HEADLINE},
                      "b": {m: mb.get(m) for m in HEADLINE}})
    return {"gate": result.model_dump(mode="json"), "items": items,
            "config_changed": run_a.config_hash != run_b.config_hash}


def _annotation(request: Request, item_id: str) -> Any:
    from chordscribe.annotations.annotate import load_item

    d = _state(request)[0].eval_dataset / item_id
    if not item_id.replace("_", "").isalnum() or not (d / "annotation.json").exists():
        raise HTTPException(404, "no such item")
    return load_item(d)


@evals_router.get("/runs/{run_id}/items/{item_id}")
def get_item(request: Request, run_id: str, item_id: str) -> dict[str, Any]:
    """Drill-down: reference vs predicted (vs pre-review) chords, corrections + reviews."""
    from chordscribe.evals.store import list_reviews

    run = _run(request, run_id)
    result = next((r for r in run.items if r.id == item_id), None)
    if result is None:
        raise HTTPException(404, "item not in this run")
    item, _ = _annotation(request, item_id)
    window = result.window_s or run.max_duration_s
    with _conn(request) as conn:
        reviews = list_reviews(conn, run_id, item_id)
    return {
        "result": result.model_dump(mode="json"),
        "window_s": window,
        "reference": {"chords": [[c.start, c.end, c.label] for c in item.chords
                                 if c.start < window],
                      "key": item.key_label, "beats": [b for b in item.beats if b < window],
                      "label_quality": item.tags.label_quality},
        "predicted": result.extra.get("predicted_chords"),
        "raw": result.extra.get("raw_chords"),
        "corrections": result.extra.get("corrections", []),
        "reviews": {str(k): v for k, v in reviews.items()},
    }


class ReviewBody(BaseModel):
    verdict: Literal["accept", "reject"]
    note: str | None = None


@evals_router.post("/runs/{run_id}/items/{item_id}/corrections/{index}/review")
def review_correction(request: Request, run_id: str, item_id: str, index: int,
                      body: ReviewBody) -> dict[str, Any]:
    from chordscribe.evals.store import save_review

    run = _run(request, run_id)
    result = next((r for r in run.items if r.id == item_id), None)
    corrections = result.extra.get("corrections", []) if result else []
    if not 0 <= index < len(corrections):
        raise HTTPException(404, "no such correction")
    with _conn(request) as conn:
        save_review(conn, run_id, item_id, index, body.verdict, body.note)
    return {"ok": True, "verdict": body.verdict}


@evals_router.get("/items/{item_id}/audio")
def item_audio(request: Request, item_id: str) -> FileResponse:
    """Local playback only (never committed audio): the item's recording, decoded once to a
    small 16-bit WAV of the evaluated window so browsers can seek in it."""
    from chordscribe.config import PipelineConfig
    from chordscribe.evals.dataset import AudioIndex, regenerate
    from chordscribe.pipeline.extract import decode_audio

    settings = _state(request)[0]
    item, _ = _annotation(request, item_id)
    cache = PipelineConfig().cache_dir
    out = cache / "dashboard_audio" / f"{item_id}.wav"
    if not out.exists():
        source = None
        if item.audio is not None:
            source = AudioIndex(cache / "audio_index.json").find(
                item.audio.filename, item.audio.sha256, list(settings.audio_dirs))
        stream = item.audio.audio_stream if item.audio is not None and source else None
        if source is None and item.audio_recipe is not None:
            source, _ = regenerate(item.audio_recipe, item.id, cache)
        if source is None:
            raise HTTPException(404, "audio not available on this machine")
        out.parent.mkdir(parents=True, exist_ok=True)
        decode_audio(source, out, sample_rate=22050, duration_s=90.0, audio_stream=stream,
                     channels=1, sample_format="pcm_s16le")
    return FileResponse(out, media_type="audio/wav")


@evals_router.get("/gate")
def gate_status(request: Request) -> dict[str, Any]:
    """The committed baseline's headline numbers (for the dashboard header)."""
    from chordscribe.evals.runner import load_run_json

    path = Path("data/evals/baseline.json")
    if not path.exists():
        raise HTTPException(404, "no baseline")
    run = load_run_json(path)
    summary = run.summary.get("all", {})
    return {"run_id": run.run_id, "name": run.name, "config_hash": run.config_hash,
            "metrics": {m: json.loads(s.model_dump_json()) if (s := summary.get(m)) else None
                        for m in HEADLINE}}


# --------------------------------------------------------------------------- module app
app = create_app()   # `uvicorn chordscribe.api.app:app`; settings from the environment
