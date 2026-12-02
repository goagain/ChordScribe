"""Orchestrator: wires stage outputs to inputs, runs each stage through the cache,
records a per-stage report, and writes the user-facing output files."""

from __future__ import annotations

import logging
import shutil
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from chordscribe.agent.stages import HarmonyStage, ReviewStage
from chordscribe.analysis.harmony import harmony_markdown
from chordscribe.cache import StageCache, cache_key
from chordscribe.config import PipelineConfig
from chordscribe.device import resolve_device
from chordscribe.observability.tracing import current_span, set_attributes, traced
from chordscribe.pipeline.audio_io import sha256_file
from chordscribe.pipeline.base import Stage, StageContext, Storage
from chordscribe.pipeline.chords import ChordStage
from chordscribe.pipeline.extract import ExtractStage
from chordscribe.pipeline.key import KeyStage
from chordscribe.pipeline.melody import MelodyStage
from chordscribe.pipeline.models import (
    AnalysisResult,
    AudioRef,
    ChordInput,
    ChordSequence,
    ExtractInput,
    FileRef,
    HarmonyInput,
    KeyInput,
    MelodyInput,
    QuantizeInput,
    ReviewInput,
    RhythmInput,
    RunReport,
    ScoreInput,
    SeparateInput,
    StageRun,
    Stems,
)
from chordscribe.pipeline.quantize import QuantizeStage
from chordscribe.pipeline.rhythm import RhythmStage
from chordscribe.pipeline.score import ScoreStage
from chordscribe.pipeline.separate import SeparateStage
from chordscribe.version import version

log = logging.getLogger("chordscribe")

InModel = TypeVar("InModel", bound=BaseModel)
OutModel = TypeVar("OutModel", bound=BaseModel)


def _version() -> str:
    return version()


@dataclass
class StageRunner:
    """Runs stages through the content-addressed cache and records what happened."""

    storage: Storage
    device: str
    force: bool = False
    runs: list[StageRun] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.cache = StageCache(self.storage.root)

    @traced(lambda self, stage, inp: f"stage {stage.name}",
            attributes=lambda self, stage, inp: {
                "chordscribe.stage.name": stage.name, "chordscribe.stage.version": stage.version,
                "chordscribe.stage.resource": stage.resource})
    def run(self, stage: Stage[InModel, OutModel], inp: InModel) -> OutModel:
        key = cache_key(stage.name, stage.version, stage.config_fingerprint(), inp)
        device = self.device if stage.resource == "gpu" else "cpu"
        t0 = time.perf_counter()

        cached = None if self.force else self.cache.load(stage.name, key, stage.output_model)
        if cached is not None:
            out = cached
            # Report the device that *produced* the entry (it may be the other machine).
            device = str(self.cache.load_meta(stage.name, key).get("device", "unknown"))
        else:
            work = self.cache.new_work_dir(stage.name, key)
            ctx = StageContext(storage=self.storage, work_dir=work,
                               final_dir=self.cache.entry_dir(stage.name, key), device=device,
                               log=log.getChild(stage.name))
            try:
                out = stage.run(inp, ctx)
                self.cache.commit(stage.name, key, work, out, meta={
                    "device": device, "compute_s": round(time.perf_counter() - t0, 3),
                    "created_at": datetime.now(UTC).isoformat()})
            except BaseException:
                self.cache.discard(work)
                raise

        elapsed = time.perf_counter() - t0
        set_attributes(current_span(), {"chordscribe.cache.hit": cached is not None,
                                        "chordscribe.cache.key": key,
                                        "chordscribe.stage.device": device})
        self.runs.append(StageRun(name=stage.name, version=stage.version, cache_key=key,
                                  cache_hit=cached is not None, duration_s=round(elapsed, 3),
                                  resource=stage.resource, device=device))
        log.info("%-9s %s %6.2fs  (%s)", stage.name, "hit " if cached else "miss", elapsed,
                 device)
        return out  # type: ignore[return-value]


def harmonic_source(stems: Stems, config: PipelineConfig) -> tuple[list[AudioRef], bool]:
    """Audio for chords + key, and whether it is an unseparated mix (-> HPSS).
    Default: the full mix even when stems exist (ADR-040); the melody still uses stems."""
    if config.chords.source == "stems" and stems.separated:
        return stems.harmonic(), False
    return [stems.mixture], True


def _job_attributes(source: Path, config: PipelineConfig, *args: object,
                    **kwargs: object) -> dict[str, object]:
    return {"chordscribe.source.name": source.name, "chordscribe.config.hash": config.output_hash(),
            "chordscribe.agent.enabled": config.agent.enabled,
            "chordscribe.separation": config.separate.backend}


def _job_result(result: AnalysisResult, span: Any) -> None:
    stages = result.report.stages
    set_attributes(span, {
        "chordscribe.source.sha256": result.report.source_sha256,
        "chordscribe.device": result.report.device,
        "chordscribe.cache.hits": sum(s.cache_hit for s in stages),
        "chordscribe.stages": len(stages),
        "chordscribe.key": result.key.label,
        "chordscribe.chords.segments": len(result.chords.segments),
        "chordscribe.review.corrections": (sum(c.applied for c in result.review.corrections)
                                           if result.review else None),
        "chordscribe.llm.cost_usd": result.review.usage.cost_usd if result.review else None,
    })


@traced("chordscribe.job", attributes=_job_attributes, on_result=_job_result)
def run_pipeline(source: Path, config: PipelineConfig, out_dir: Path | None = None,
                 force: bool = False) -> AnalysisResult:
    started = datetime.now(UTC)
    storage = Storage(config.cache_dir)
    device = resolve_device(config.device)
    runner = StageRunner(storage=storage, device=device, force=force)

    src = FileRef(path=str(source.resolve()), sha256=sha256_file(source))
    audio = runner.run(ExtractStage(config.extract), ExtractInput(source=src))
    stems = runner.run(SeparateStage(config.separate), SeparateInput(audio=audio))
    harmonic, is_mix = harmonic_source(stems, config)
    beats = runner.run(RhythmStage(config.rhythm), RhythmInput(audio=stems.mixture))
    key = runner.run(KeyStage(config.key), KeyInput(audio=harmonic, is_mixture=is_mix))
    chords = runner.run(ChordStage(config.chords),
                        ChordInput(audio=harmonic, is_mixture=is_mix, beats=beats))
    melody_audio = stems.melody_source(config.melody.source)
    if melody_audio == stems.mixture:
        log.warning("Melody is tracked on the unseparated mix; expect bass/accompaniment "
                    "confusions. Enable separation for usable melody.")
    melody = runner.run(MelodyStage(config.melody), MelodyInput(audio=melody_audio))
    review = None
    if config.agent.enabled:                       # Phase 4: LLM correction loop
        review = runner.run(ReviewStage(config.agent, config.chords),
                            ReviewInput(chords=chords, key=key, beats=beats, audio=harmonic,
                                        is_mixture=is_mix))
        chords, key = review.chords, review.key
    harmony = runner.run(HarmonyStage(config.agent), HarmonyInput(chords=chords, key=key))
    quantized = runner.run(QuantizeStage(config.quantize),
                           QuantizeInput(melody=melody, chords=chords, beats=beats))
    score = runner.run(ScoreStage(config.score),
                       ScoreInput(quantized=quantized, key=key, melody=melody,
                                  title=source.stem))

    report = RunReport(chordscribe_version=_version(), started_at=started,
                       source_sha256=src.sha256, device=device,
                       config=config.model_dump(mode="json"), stages=runner.runs)
    result = AnalysisResult(source_name=source.name, audio=audio, beats=beats, key=key,
                            chords=chords, melody=melody, quantized=quantized, score=score,
                            report=report, review=review, harmony=harmony)
    if out_dir is not None:
        write_outputs(result, storage, out_dir)
    return result


def write_lab(chords: ChordSequence, path: Path) -> None:
    lines = [f"{s.start:.4f}\t{s.end:.4f}\t{s.label}" for s in chords.segments]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_outputs(result: AnalysisResult, storage: Storage, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    write_lab(result.chords, out_dir / "chords.lab")
    files["chords"] = out_dir / "chords.lab"
    copies = {"midi": (result.score.midi_path, "melody.mid"),
              "musicxml": (result.score.musicxml_path, "score.musicxml"),
              "pdf": (result.score.pdf_path, "score.pdf"),
              "transposed": (result.score.transposed_musicxml_path,
                             f"score_{result.score.instrument}.musicxml")}
    for label, (stored, name) in copies.items():
        if stored:
            shutil.copyfile(storage.resolve(stored), out_dir / name)
            files[label] = out_dir / name
    if result.harmony is not None:
        (out_dir / "harmony.md").write_text(harmony_markdown(result.harmony),
            encoding="utf-8", newline="\n")
        files["harmony"] = out_dir / "harmony.md"
    (out_dir / "analysis.json").write_text(result.model_dump_json(indent=2),
        encoding="utf-8", newline="\n")
    files["analysis"] = out_dir / "analysis.json"
    return files
