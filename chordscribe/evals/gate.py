"""Release gate: compare a run with the committed baseline (ADR-029).

Per gated metric, on gold items present in both runs:
* **fail** if the mean drop exceeds ``hard_drop`` (big drops fail even when noisy), or if
  it exceeds ``min_effect`` *and* the paired 95% bootstrap interval lies entirely below 0;
* **warn** if the drop exceeds ``min_effect`` but is not significant;
* **improved** if the gain exceeds ``min_effect`` and is significant;
* **pass** otherwise.
Comparing runs made with different pipeline configs is an error unless explicitly allowed.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import Field

from chordscribe.evals.runner import EvalRun
from chordscribe.evals.stats import Stat, paired_delta
from chordscribe.pipeline.models import Contract

Verdict = Literal["pass", "warn", "fail", "improved", "n/a"]


class GatePolicy(Contract):
    metrics: list[str] = ["chord_root", "chord_majmin", "chord_majmin_inv", "key_weighted",
                          "beat_f", "melody_onset_f1"]
    min_effect: float = Field(default=0.02, ge=0)   # smallest change we care about (absolute)
    hard_drop: float = Field(default=0.05, ge=0)    # fail regardless of significance
    alpha: float = 0.05
    n_boot: int = 2000
    label_quality: list[str] = ["gold"]             # which items the gate judges

    @classmethod
    def from_toml(cls, path: Path) -> GatePolicy:
        with path.open("rb") as f:
            return cls.model_validate(tomllib.load(f).get("gate", {}))


class MetricVerdict(Contract):
    metric: str
    baseline: float | None
    current: float | None
    delta: Stat | None
    verdict: Verdict


class GateResult(Contract):
    passed: bool
    config_match: bool
    compared_items: list[str]
    missing_items: list[str]           # in baseline but not evaluated now
    new_items: list[str]
    verdicts: list[MetricVerdict]


class ConfigMismatch(ValueError):
    pass


def _gated_ids(run: EvalRun, policy: GatePolicy) -> set[str]:
    return {r.id for r in run.items
            if r.skipped is None and r.tags.get("label_quality") in policy.label_quality}


def judge(delta: Stat | None, policy: GatePolicy) -> Verdict:
    if delta is None:
        return "n/a"
    if delta.mean < -policy.hard_drop:
        return "fail"
    if delta.mean < -policy.min_effect:
        return "fail" if delta.hi < 0 else "warn"
    if delta.mean > policy.min_effect and delta.lo > 0:
        return "improved"
    return "pass"


def compare(current: EvalRun, baseline: EvalRun, policy: GatePolicy,
            allow_config_change: bool = False) -> GateResult:
    config_match = current.config_hash == baseline.config_hash
    if not config_match and not allow_config_change:
        raise ConfigMismatch(
            f"Pipeline config changed (baseline {baseline.config_hash}, current "
            f"{current.config_hash}). Compare like with like, or pass --allow-config-change "
            f"if the config change is the thing being evaluated.")
    cur_ids, base_ids = _gated_ids(current, policy), _gated_ids(baseline, policy)
    common = cur_ids & base_ids
    verdicts = []
    for m in policy.metrics:
        cur, base = current.by_item(m, common), baseline.by_item(m, common)
        delta = paired_delta(cur, base, n_boot=policy.n_boot, alpha=policy.alpha)
        cur_vals = [v for v in cur.values() if v is not None]
        base_vals = [v for v in base.values() if v is not None]
        verdicts.append(MetricVerdict(
            metric=m,
            baseline=round(sum(base_vals) / len(base_vals), 4) if base_vals else None,
            current=round(sum(cur_vals) / len(cur_vals), 4) if cur_vals else None,
            delta=delta, verdict=judge(delta, policy)))
    return GateResult(passed=all(v.verdict != "fail" for v in verdicts) and bool(common),
                      config_match=config_match, compared_items=sorted(common),
                      missing_items=sorted(base_ids - cur_ids),
                      new_items=sorted(cur_ids - base_ids),
                      verdicts=verdicts)
