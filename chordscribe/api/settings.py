"""API/worker settings from the environment (the NAS and GPU compose files set these)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


def _bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class ApiSettings:
    storage_root: Path = Path(".cache/api")          # uploads + job state (gitignored locally)
    queue_mode: Literal["inline", "rq"] = "inline"
    redis_url: str = "redis://localhost:6379/0"
    max_duration_s: float = 90.0                      # ADR-005: the API rejects longer clips
    max_upload_mb: float = 200.0
    gpu_dispatch: bool = False                        # ADR-047 (rq mode on the NAS)
    gpu_pickup_timeout_s: float = 20.0                # ADR-015
    job_timeout_s: int = 1800
    config_path: Path | None = None                   # base pipeline config (TOML)
    default_llm_provider: str = "heuristic"           # no API key in a public demo
    eval_history: Path = Path("data/evals/history.sqlite")
    eval_dataset: Path = Path("data/annotations")
    audio_dirs: tuple[Path, ...] = field(default_factory=lambda: (Path("data/audio"),))
    dashboard_dir: Path = Path("dashboard/dist")
    cors_origins: tuple[str, ...] = ("http://localhost:5173",)

    @classmethod
    def from_env(cls) -> ApiSettings:
        env = os.environ.get
        mode = env("CHORDSCRIBE_QUEUE", "inline")
        if mode not in ("inline", "rq"):
            raise ValueError(f"CHORDSCRIBE_QUEUE must be inline or rq, not {mode!r}")
        audio_dirs = env("CHORDSCRIBE_AUDIO_DIRS")
        return cls(
            storage_root=Path(env("CHORDSCRIBE_STORAGE_ROOT", ".cache/api")),
            queue_mode=mode,  # type: ignore[arg-type]
            redis_url=env("REDIS_URL", "redis://localhost:6379/0"),
            max_duration_s=float(env("CHORDSCRIBE_MAX_DURATION_S", "90")),
            max_upload_mb=float(env("CHORDSCRIBE_MAX_UPLOAD_MB", "200")),
            gpu_dispatch=_bool("CHORDSCRIBE_GPU_DISPATCH", mode == "rq"),
            gpu_pickup_timeout_s=float(env("CHORDSCRIBE_GPU_PICKUP_TIMEOUT_S", "20")),
            job_timeout_s=int(env("CHORDSCRIBE_JOB_TIMEOUT_S", "1800")),
            config_path=Path(p) if (p := env("CHORDSCRIBE_CONFIG")) else None,
            default_llm_provider=env("CHORDSCRIBE_LLM_PROVIDER", "heuristic"),
            eval_history=Path(env("CHORDSCRIBE_EVAL_HISTORY", "data/evals/history.sqlite")),
            eval_dataset=Path(env("CHORDSCRIBE_EVAL_DATASET", "data/annotations")),
            audio_dirs=tuple(Path(p) for p in audio_dirs.split(os.pathsep)) if audio_dirs
            else (Path("data/audio"),),
            dashboard_dir=Path(env("CHORDSCRIBE_DASHBOARD_DIR", "dashboard/dist")),
            cors_origins=tuple(o for o in env("CHORDSCRIBE_CORS_ORIGINS",
                                              "http://localhost:5173").split(",") if o),
        )
