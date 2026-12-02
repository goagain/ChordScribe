"""Evaluate the pipeline on every dataset item and aggregate by slice (ADR-025..027)."""

from __future__ import annotations

import logging
import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chordscribe.config import PipelineConfig
from chordscribe.evals.dataset import EvalItem, dataset_hash
from chordscribe.evals.metrics import ALL_METRICS, Metrics, correction_outcomes, score_item
from chordscribe.evals.stats import Stat, bootstrap_mean
from chordscribe.observability.tracing import set_attributes, traced
from chordscribe.pipeline.models import Contract
from chordscribe.pipeline.runner import run_pipeline

log = logging.getLogger("chordscribe.evals")

# Slices every report breaks results down by (ADR-017 tags).
SLICE_KEYS = ("difficulty", "genre", "label_quality")


class ItemResult(Contract):
    id: str
    tags: dict[str, Any]
    metrics: Metrics = {}
    skipped: str | None = None
    regenerated: bool = False
    window_s: float | None = None
    runtime_s: float | None = None
    stage_cache_hits: int = 0
    extra: dict[str, Any] = {}              # e.g. metamorphic results


class EvalRun(Contract):
    run_id: str
    name: str
    created_at: datetime
    git_sha: str | None
    git_dirty: bool
    config_hash: str
    config: dict[str, Any]
    dataset_hash: str
    portable: bool
    max_duration_s: float
    items: list[ItemResult]
    summary: dict[str, dict[str, Stat | None]]    # slice -> metric -> stat

    def by_item(self, metric: str, subset: set[str] | None = None) -> dict[str, float | None]:
        return {r.id: r.metrics.get(metric) for r in self.items
                if r.skipped is None and (subset is None or r.id in subset)}


def config_hash(config: PipelineConfig) -> str:
    return config.output_hash()


def git_state() -> tuple[str | None, bool]:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                    text=True, check=True).stdout.strip())
        return sha, dirty
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None, True                       # no repo or no commits yet


def slice_items(results: list[ItemResult]) -> dict[str, list[ItemResult]]:
    slices: dict[str, list[ItemResult]] = {"all": [r for r in results if r.skipped is None]}
    for key in SLICE_KEYS:
        for r in slices["all"]:
            value = r.tags.get(key)
            if value:
                slices.setdefault(f"{key}={value}", []).append(r)
    return slices


def summarize(results: list[ItemResult]) -> dict[str, dict[str, Stat | None]]:
    return {name: {m: bootstrap_mean([r.metrics.get(m) for r in rs]) for m in ALL_METRICS}
            for name, rs in slice_items(results).items()}


def _item_result(r: ItemResult, span: object) -> None:
    set_attributes(span, {"chordscribe.eval.skipped": r.skipped,  # type: ignore[arg-type]
                          **{f"chordscribe.eval.metric.{k}": v for k, v in r.metrics.items()}})


@traced("eval.item",
        attributes=lambda ei, config, max_duration_s, force=False: {
            "chordscribe.eval.item": ei.item.id,
            "chordscribe.eval.difficulty": ei.item.tags.difficulty,
            "chordscribe.eval.label_quality": ei.item.tags.label_quality},
        on_result=_item_result)
def evaluate_item(ei: EvalItem, config: PipelineConfig, max_duration_s: float,
                  force: bool = False) -> ItemResult:
    item = ei.item
    tags = {"difficulty": item.tags.difficulty, "genre": item.tags.genre,
            "label_quality": item.tags.label_quality, "license": item.tags.license}
    if ei.skip_reason is not None or ei.audio_path is None:
        return ItemResult(id=item.id, tags=tags, skipped=ei.skip_reason or "no audio")

    data = config.model_dump()
    data["extract"]["max_duration_s"] = max_duration_s
    data["extract"]["audio_stream"] = None if ei.regenerated else (
        item.audio.audio_stream if item.audio else None)
    cfg = PipelineConfig.model_validate(data)

    t0 = time.perf_counter()
    result = run_pipeline(ei.audio_path, cfg, out_dir=None, force=force)
    window = min(max_duration_s, result.audio.duration_s)
    metrics = score_item(
        result,
        ref_chords=[(c.start, c.end, c.label) for c in item.chords],
        ref_key=(item.key_tonic, item.key_mode),
        ref_beats=item.beats, ref_positions=item.beat_positions,
        ref_melody=ei.melody, window_end=window)
    review = correction_outcomes(result, [(c.start, c.end, c.label) for c in item.chords],
                                 (item.key_tonic, item.key_mode), window)
    # For the dashboard timeline (ADR-048): predictions, pre-review chords, corrections.
    extra: dict[str, Any] = {
        "predicted_chords": [[s.start, s.end, s.label] for s in result.chords.segments
                             if s.start < window],
        "predicted_key": result.key.label}
    if result.review is not None:
        extra["raw_chords"] = [[s.start, s.end, s.label]
                               for s in result.review.raw_chords.segments if s.start < window]
        extra["corrections"] = [c.model_dump(mode="json", exclude={"tool_calls"})
                                | {"tool_calls": len(c.tool_calls)}
                                for c in result.review.corrections]
    if review:
        extra["review"] = review
    return ItemResult(id=item.id, tags=tags, metrics={k: _r(v) for k, v in metrics.items()},
                      regenerated=ei.regenerated, window_s=round(window, 3),
                      runtime_s=round(time.perf_counter() - t0, 2),
                      stage_cache_hits=sum(s.cache_hit for s in result.report.stages),
                      extra=extra)


def _r(v: float | None) -> float | None:
    return None if v is None else round(v, 4)


@traced("eval.run", attributes=lambda items, config, name, max_duration_s, portable, force=False: {
    "chordscribe.eval.name": name, "chordscribe.eval.items": len(items),
    "chordscribe.config.hash": config.output_hash(), "chordscribe.eval.portable": portable})
def run_eval(items: list[EvalItem], config: PipelineConfig, name: str, max_duration_s: float,
             portable: bool, force: bool = False) -> EvalRun:
    results = []
    for ei in items:
        res = evaluate_item(ei, config, max_duration_s, force)
        if res.skipped:
            log.warning("skip %-34s %s", ei.item.id, res.skipped)
        else:
            log.info("done %-34s majmin=%s  key=%s  beat_f=%s  melody_f1=%s  (%.1fs)",
                     ei.item.id, res.metrics.get("chord_majmin"), res.metrics.get("key_weighted"),
                     res.metrics.get("beat_f"), res.metrics.get("melody_onset_f1"),
                     res.runtime_s or 0)
        results.append(res)
    sha, dirty = git_state()
    return EvalRun(
        run_id=datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6],
        name=name, created_at=datetime.now(UTC), git_sha=sha, git_dirty=dirty,
        config_hash=config_hash(config),
        config=config.model_dump(mode="json", exclude={"cache_dir"}),
        dataset_hash=dataset_hash(items), portable=portable, max_duration_s=max_duration_s,
        items=results, summary=summarize(results))


DASHBOARD_EXTRAS = ("predicted_chords", "raw_chords", "corrections", "predicted_key")


def for_baseline(run: EvalRun) -> EvalRun:
    """The committed baseline keeps metrics only; timelines live in the local history."""
    items = [r.model_copy(update={"extra": {k: v for k, v in r.extra.items()
                                            if k not in DASHBOARD_EXTRAS}}) for r in run.items]
    return run.model_copy(update={"items": items})


def save_run_json(run: EvalRun, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(run.model_dump_json(indent=2), encoding="utf-8", newline="\n")


def load_run_json(path: Path) -> EvalRun:
    return EvalRun.model_validate_json(path.read_text(encoding="utf-8"))
