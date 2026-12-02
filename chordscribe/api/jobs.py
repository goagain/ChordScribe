"""Job records as JSON files on shared storage (ADR-046), and job options -> pipeline config."""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from chordscribe.api.settings import ApiSettings
from chordscribe.config import Instrument, PipelineConfig

JobStatus = Literal["queued", "running", "done", "failed"]
DOWNLOADABLE = ("chords.lab", "melody.mid", "score.musicxml", "score.pdf", "analysis.json",
                "harmony.md")


class JobOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent: bool = False
    explain: bool = False
    explain_language: str = "en"
    llm_provider: Literal["anthropic", "heuristic"] | None = None
    separation: Literal["demucs", "passthrough"] | None = None
    melody_source: Literal["auto", "vocals", "other", "mixture"] = "auto"
    instrument: Instrument = "concert"
    start_s: float = Field(default=0.0, ge=0)
    audio_stream: int | None = Field(default=None, ge=0)


class JobRecord(BaseModel):
    id: str
    status: JobStatus = "queued"
    phase: str = "queued"
    created_at: datetime
    updated_at: datetime
    filename: str
    sha256: str
    upload_path: str                         # relative to the storage root
    duration_s: float | None = None
    options: JobOptions = JobOptions()
    error: str | None = None
    gpu_route: str | None = None             # "gpu", "cpu_fallback (...)" (ADR-047)
    files: list[str] = []
    summary: dict[str, Any] = {}
    trace_carrier: dict[str, str] = {}       # W3C trace context from the request (ADR-044)


def new_job_id() -> str:
    return uuid.uuid4().hex


class JobStore:
    """One directory per job: ``<root>/jobs/<id>/job.json`` (+ ``out/`` with results)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "jobs").mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        if not job_id.isalnum():                 # ids are hex; refuse anything path-like
            raise KeyError(job_id)
        return self.root / "jobs" / job_id

    def save(self, record: JobRecord) -> JobRecord:
        d = self.job_dir(record.id)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"job.json.{uuid.uuid4().hex[:6]}.tmp"
        tmp.write_text(record.model_dump_json(indent=2), encoding="utf-8", newline="\n")
        os.replace(tmp, d / "job.json")          # atomic: readers never see half a file
        return record

    def get(self, job_id: str) -> JobRecord:
        f = self.job_dir(job_id) / "job.json"
        if not f.exists():
            raise KeyError(job_id)
        return JobRecord.model_validate_json(f.read_text(encoding="utf-8"))

    def update(self, job_id: str, **fields: Any) -> JobRecord:
        record = self.get(job_id).model_copy(update={**fields, "updated_at": datetime.now(UTC)})
        return self.save(record)

    def list(self, limit: int = 50) -> list[JobRecord]:
        records = []
        for f in (self.root / "jobs").glob("*/job.json"):
            try:
                records.append(JobRecord.model_validate_json(f.read_text(encoding="utf-8")))
            except (ValueError, OSError):
                continue
        return sorted(records, key=lambda r: r.created_at, reverse=True)[:limit]


def build_config(settings: ApiSettings, options: JobOptions) -> PipelineConfig:
    """Base config (TOML or defaults) + the job's options + API limits."""
    base = PipelineConfig.from_toml(settings.config_path) if settings.config_path \
        else PipelineConfig()
    data = base.model_dump()
    data["extract"].update(start_s=options.start_s, audio_stream=options.audio_stream,
                           max_duration_s=settings.max_duration_s)
    if options.separation:
        data["separate"]["backend"] = options.separation
    data["melody"]["source"] = options.melody_source
    data["score"]["instrument"] = options.instrument
    if options.agent or options.explain:
        data["agent"]["enabled"] = True
        data["agent"]["explain"] = options.explain
        data["agent"]["explain_language"] = options.explain_language
        provider = options.llm_provider or settings.default_llm_provider
        data["agent"]["llm"]["provider"] = provider
        if provider == "heuristic":
            for tier in ("cheap", "strong"):
                data["agent"]["llm"][tier]["models"] = ["heuristic"]
    return PipelineConfig.model_validate(data)


def summarize(result: Any) -> dict[str, Any]:
    """Small, UI-friendly summary of an AnalysisResult."""
    review = result.review
    sep = next((s for s in result.report.stages if s.name == "separate"), None)
    return {
        "key": result.key.label,
        "tempo_bpm": result.beats.tempo_bpm,
        "time_signature": str(result.beats.time_signature),
        "chords": [[s.start, s.end, s.label] for s in result.chords.segments],
        "melody_notes": len(result.melody.notes),
        "patterns": sorted({p.digits for p in result.harmony.patterns}) if result.harmony else [],
        "corrections": sum(c.applied for c in review.corrections) if review else None,
        "llm_cost_usd": review.usage.cost_usd if review else None,
        "separate_device": sep.device if sep else None,
        "cache_hits": sum(s.cache_hit for s in result.report.stages),
        "stages": len(result.report.stages),
    }


def dump_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
