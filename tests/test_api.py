"""Phase 6: API jobs (inline mode), limits, GPU dispatch + fallback, cache warming, trace
continuity, eval endpoints, and an optional real-Redis RQ integration test."""

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from chordscribe.api.app import create_app
from chordscribe.api.gpu import dispatch_gpu_stages, warm_gpu_stages
from chordscribe.api.queueing import CANCELED, FAILED, FINISHED, QUEUED, STARTED
from chordscribe.api.settings import ApiSettings
from chordscribe.config import PipelineConfig
from tests.conftest import write_wav


@pytest.fixture
def api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, demo_render) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("CHORDSCRIBE_CACHE_DIR", str(tmp_path / "cache"))
    y, _ = demo_render
    clip = write_wav(tmp_path / "clip.wav", y[: 22050 * 8], 22050)
    settings = ApiSettings(storage_root=tmp_path / "storage", queue_mode="inline",
                           max_duration_s=12, eval_history=tmp_path / "h.sqlite",
                           eval_dataset=tmp_path / "ds", dashboard_dir=tmp_path / "none")
    return {"settings": settings, "clip": clip, "tmp": tmp_path, "y": y}


def _wait_done(client: TestClient, job_id: str, timeout: float = 120) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.3)
    raise AssertionError(f"job {job_id} did not finish: {job}")


def test_upload_job_runs_and_results_download(api_env: dict[str, Any]) -> None:
    with TestClient(create_app(api_env["settings"])) as client:
        assert client.get("/api/health").json()["queue"] == "inline"
        with api_env["clip"].open("rb") as f:
            r = client.post("/api/jobs", files={"file": ("my song.wav", f, "audio/wav")},
                            data={"options": json.dumps({"separation": "passthrough",
                                                         "agent": True})})
        assert r.status_code == 202, r.text
        job = r.json()
        assert job["status"] == "queued" and job["duration_s"] == pytest.approx(8, abs=0.2)
        done = _wait_done(client, job["id"])
        assert done["status"] == "done", done["error"]
        assert done["summary"]["key"] == "C major"
        assert done["summary"]["corrections"] is not None         # heuristic review ran
        assert "chords.lab" in done["files"] and "harmony.md" in done["files"]
        lab = client.get(f"/api/jobs/{job['id']}/files/chords.lab")
        assert lab.status_code == 200 and "\tC\n" in lab.text
        assert client.get("/api/jobs").json()[0]["id"] == job["id"]


def test_upload_limits_and_validation(api_env: dict[str, Any]) -> None:
    tmp = api_env["tmp"]
    long_clip = write_wav(tmp / "long.wav", np.tile(api_env["y"], 2)[: 22050 * 20], 22050)
    junk = tmp / "junk.wav"
    junk.write_bytes(b"not audio at all")
    with TestClient(create_app(api_env["settings"])) as client:
        def post(path: Path, name: str, options: str = "{}") -> Any:
            with path.open("rb") as f:
                return client.post("/api/jobs", files={"file": (name, f)},
                                   data={"options": options})
        assert post(long_clip, "long.wav").status_code == 413          # 20 s > 12 s limit
        assert post(long_clip, "long.wav", '{"start_s": 10}').status_code == 202  # window fits
        assert post(api_env["clip"], "virus.exe").status_code == 415
        assert post(api_env["clip"], "a.wav", '{"bogus": 1}').status_code == 422
        assert post(junk, "junk.wav").status_code == 422
        assert client.get("/api/jobs/nope").status_code == 404
        assert client.get("/api/jobs/abc/files/..%2Fjob.json").status_code == 404
        assert client.get("/api/jobs/abc/files/secrets.txt").status_code == 404


# ---------------------------------------------------------------- GPU dispatch (ADR-047)
class FakeHandle:
    def __init__(self, statuses: list[str], cancel_ok: bool = True) -> None:
        self.statuses = statuses
        self.cancel_ok = cancel_ok
        self.canceled = False

    def status(self) -> str:
        if self.canceled:
            return CANCELED
        return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]

    def cancel(self) -> bool:
        self.canceled = self.cancel_ok
        return self.cancel_ok


class FakeBackend:
    supports_remote = True

    def __init__(self, gpu_workers: int, handles: dict[str, FakeHandle]) -> None:
        self.gpu_workers = gpu_workers
        self.handles = handles
        self.enqueued: list[tuple[str, str]] = []

    def submit_job(self, job_id: str) -> None:
        raise AssertionError("not used")

    def enqueue_stage(self, queue: str, func: Any, *args: Any) -> FakeHandle:
        self.enqueued.append((queue, args[-1]))           # last arg = device
        return self.handles[queue]

    def live_workers(self, queue: str) -> int:
        return self.gpu_workers if queue == "gpu" else 1


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


def _dispatch(backend: FakeBackend, timeout: float = 20) -> str:
    clock = Clock()
    return dispatch_gpu_stages(backend, Path("x.wav"), PipelineConfig(), timeout,
                               clock=clock, sleep=clock.sleep)


def test_no_gpu_worker_goes_straight_to_cpu() -> None:
    b = FakeBackend(0, {"cpu_fallback": FakeHandle([FINISHED])})
    assert _dispatch(b) == "cpu_fallback (no gpu worker online)"
    assert b.enqueued == [("cpu_fallback", "cpu")]


def test_gpu_pickup_timeout_cancels_and_falls_back() -> None:
    gpu = FakeHandle([QUEUED])                            # nobody picks it up
    b = FakeBackend(1, {"gpu": gpu, "cpu_fallback": FakeHandle([FINISHED])})
    assert _dispatch(b, timeout=20) == "cpu_fallback (gpu pickup timeout 20s)"
    assert gpu.canceled and [q for q, _ in b.enqueued] == ["gpu", "cpu_fallback"]


def test_gpu_worker_runs_it() -> None:
    b = FakeBackend(1, {"gpu": FakeHandle([QUEUED, STARTED, STARTED, FINISHED])})
    assert _dispatch(b) == "gpu" and b.enqueued == [("gpu", "cuda")]


def test_cancel_race_never_runs_twice() -> None:
    """Still 'queued' at the deadline, but the GPU worker grabs it before cancel lands:
    wait for the GPU result instead of also running it on the CPU."""
    gpu = FakeHandle([QUEUED] * 200 + [FINISHED], cancel_ok=False)
    b = FakeBackend(1, {"gpu": gpu})
    assert _dispatch(b, timeout=5) == "gpu" and [q for q, _ in b.enqueued] == ["gpu"]


def test_gpu_failure_retries_once_on_cpu_and_cpu_failure_raises() -> None:
    b = FakeBackend(1, {"gpu": FakeHandle([STARTED, FAILED]),
                        "cpu_fallback": FakeHandle([FINISHED])})
    assert _dispatch(b) == "cpu_fallback (gpu job failed)"
    b = FakeBackend(0, {"cpu_fallback": FakeHandle([FAILED])})
    with pytest.raises(RuntimeError, match="CPU fallback too"):
        _dispatch(b)


def test_warmed_stages_are_cache_hits_for_the_pipeline(api_env: dict[str, Any]) -> None:
    """The cache-warming contract: whatever machine ran warm_gpu_stages, the pipeline then
    reuses extract + separate from the shared cache (ADR-047)."""
    from chordscribe.pipeline.runner import run_pipeline

    cfg = PipelineConfig.model_validate({"separate": {"backend": "passthrough"},
                                         "score": {"pdf": False}})
    assert warm_gpu_stages(str(api_env["clip"]), cfg.model_dump(mode="json"), {}, "cpu") == "cpu"
    result = run_pipeline(api_env["clip"], cfg)
    hits = {s.name: s.cache_hit for s in result.report.stages}
    assert hits["extract"] and hits["separate"] and not hits["rhythm"]


# ---------------------------------------------------------------- tracing
def test_one_trace_from_http_request_to_worker(api_env: dict[str, Any]) -> None:
    from tests.test_observability import _EXPORTER

    _EXPORTER.clear()
    with TestClient(create_app(api_env["settings"])) as client:
        with api_env["clip"].open("rb") as f:
            job = client.post("/api/jobs", files={"file": ("c.wav", f)},
                              data={"options": '{"separation": "passthrough"}'}).json()
        _wait_done(client, job["id"])
    finished = _EXPORTER.get_finished_spans()
    # other tests' background jobs may still be emitting spans: select this job's trace
    [worker] = [s for s in finished if s.name == "worker.job"
                and s.attributes.get("chordscribe.job.id") == job["id"]]
    mine = [s for s in finished if s.context.trace_id == worker.context.trace_id]
    spans = {s.name: s for s in mine}
    api, stage = spans["api.create_job"], spans["stage chords"]
    assert spans["POST /api/jobs"].parent is None        # FastAPI's own server span is root
    assert worker.context.trace_id == api.context.trace_id == stage.context.trace_id
    assert worker.parent.span_id == api.context.span_id
    assert spans["chordscribe.job"].parent.span_id == worker.context.span_id


# ---------------------------------------------------------------- eval endpoints
def _seed_eval(api_env: dict[str, Any]) -> tuple[str, str]:
    from chordscribe.evals.runner import EvalRun, ItemResult, summarize
    from chordscribe.evals.store import connect, save_run
    from chordscribe.evals.synthetic_suite import write_suite

    ds = api_env["settings"].eval_dataset
    write_suite(ds, api_env["tmp"] / "audio")
    tags = {"difficulty": "synthetic", "label_quality": "gold"}
    corr = {"kind": "chord", "segment_id": 1, "start": 2.4, "end": 4.8, "before": "E:min",
            "after": "G", "llm_confidence": 0.8, "rationale": "bass G", "applied": True,
            "model": "m", "tool_calls": 2}

    def run(run_id: str, majmin: float) -> EvalRun:
        items = [ItemResult(id="synth_pop_c_100", tags=tags,
                            metrics={"chord_majmin": majmin, "chord_root": majmin},
                            window_s=20.0,
                            extra={"predicted_chords": [[0, 2.4, "C"], [2.4, 4.8, "G"]],
                                   "raw_chords": [[0, 2.4, "C"], [2.4, 4.8, "E:min"]],
                                   "corrections": [corr]})]
        return EvalRun(run_id=run_id, name=run_id, created_at="2026-12-01T00:00:00Z",  # type: ignore[arg-type]
                       git_sha=None, git_dirty=True, config_hash="c", config={},
                       dataset_hash="d", portable=True, max_duration_s=90, items=items,
                       summary=summarize(items))
    with connect(api_env["settings"].eval_history) as conn:
        save_run(conn, run("run-a", 0.80))
        save_run(conn, run("run-b", 0.90))
    return "run-a", "run-b"


def test_eval_endpoints_runs_compare_drilldown_reviews_audio(api_env: dict[str, Any]) -> None:
    a, b = _seed_eval(api_env)
    with TestClient(create_app(api_env["settings"])) as client:
        runs = client.get("/api/evals/runs").json()
        assert {r["run_id"] for r in runs} == {a, b}
        assert next(r for r in runs if r["run_id"] == b)["metrics"]["chord_majmin"] == 0.9
        cmp = client.get(f"/api/evals/compare?a={a}&b={b}").json()
        majmin = next(v for v in cmp["gate"]["verdicts"] if v["metric"] == "chord_majmin")
        assert majmin["delta"]["mean"] == pytest.approx(0.1)
        item = client.get(f"/api/evals/runs/{b}/items/synth_pop_c_100").json()
        assert item["reference"]["chords"][0][2] == "C"
        assert item["predicted"][1][2] == "G" and item["raw"][1][2] == "E:min"
        assert item["corrections"][0]["before"] == "E:min"
        r = client.post(f"/api/evals/runs/{b}/items/synth_pop_c_100/corrections/0/review",
                        json={"verdict": "accept", "note": "audible G in the bass"})
        assert r.status_code == 200
        again = client.get(f"/api/evals/runs/{b}/items/synth_pop_c_100").json()
        assert again["reviews"]["0"]["verdict"] == "accept"
        assert client.post(f"/api/evals/runs/{b}/items/synth_pop_c_100/corrections/9/review",
                           json={"verdict": "accept"}).status_code == 404
        audio = client.get("/api/evals/items/synth_pop_c_100/audio")
        assert audio.status_code == 200 and audio.content[:4] == b"RIFF"
        part = client.get("/api/evals/items/synth_pop_c_100/audio",
                          headers={"Range": "bytes=0-1023"})
        assert part.status_code == 206 and len(part.content) == 1024   # seekable
        assert client.get("/api/evals/runs/nope").status_code == 404
        assert client.get("/api/evals/items/..%2F..%2Fetc/audio").status_code == 404


# ---------------------------------------------------------------- real Redis (optional)
@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("CHORDSCRIBE_TEST_REDIS"),
                    reason="set CHORDSCRIBE_TEST_REDIS=redis://... to run against real Redis")
def test_rq_mode_end_to_end_with_real_redis(api_env: dict[str, Any]) -> None:
    """API enqueues on Redis; a real RQ worker (SimpleWorker on Windows) runs the job; the GPU
    dispatch path falls back to `cpu_fallback` because no GPU worker is online."""
    import subprocess
    import sys

    from redis import Redis

    from chordscribe.api.queueing import RQBackend

    url = os.environ["CHORDSCRIBE_TEST_REDIS"]
    settings = ApiSettings(**{**api_env["settings"].__dict__, "queue_mode": "rq",
                              "redis_url": url, "gpu_dispatch": True,
                              "gpu_pickup_timeout_s": 2})
    Redis.from_url(url).flushdb()
    # Workers are separate processes running the real worker CLI, as in production
    # (RQ workers install signal handlers, which only works in a main thread).
    env = {**os.environ, "REDIS_URL": url, "CHORDSCRIBE_QUEUE": "rq",
           "CHORDSCRIBE_STORAGE_ROOT": str(settings.storage_root),
           "CHORDSCRIBE_GPU_DISPATCH": "1", "CHORDSCRIBE_GPU_PICKUP_TIMEOUT_S": "2",
           "CHORDSCRIBE_MAX_DURATION_S": str(settings.max_duration_s)}
    workers = [subprocess.Popen([sys.executable, "-m", "chordscribe.api.worker", "--queues", q],
                                env=env) for q in ("default", "cpu_fallback")]
    try:
        with TestClient(create_app(settings, RQBackend(settings))) as client:
            with api_env["clip"].open("rb") as f:
                # demucs requested -> GPU dispatch -> no gpu worker -> cpu_fallback
                job = client.post("/api/jobs", files={"file": ("c.wav", f)},
                                  data={"options": '{"separation": "demucs"}'}).json()
            done = _wait_done(client, job["id"], timeout=300)
        assert done["status"] == "done", done["error"]
        assert done["gpu_route"] == "cpu_fallback (no gpu worker online)"
        assert done["summary"]["separate_device"] == "cpu"     # produced by the fallback
    finally:
        for w in workers:
            w.terminate()
            w.wait(timeout=30)
