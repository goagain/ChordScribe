"""Phase 3: metrics, statistics, gate policy, dataset resolution, CLI end to end."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from chordscribe.evals.gate import ConfigMismatch, GatePolicy, compare, judge
from chordscribe.evals.metrics import beat_metrics, chord_metrics, key_metrics, melody_metrics
from chordscribe.evals.runner import EvalRun, ItemResult, summarize
from chordscribe.evals.stats import Stat, bootstrap_mean, paired_delta
from chordscribe.pipeline.models import Note


# ---------------------------------------------------------------- metrics
def test_chord_metrics_perfect_and_partial() -> None:
    ref = [(0.0, 2.0, "C"), (2.0, 4.0, "G:7")]
    assert chord_metrics(ref, ref, 4.0)["chord_majmin"] == 1.0
    m = chord_metrics(ref, [(0.0, 2.0, "C"), (2.0, 4.0, "G")], 4.0)
    assert m["chord_majmin"] == 1.0 and m["chord_sevenths"] == pytest.approx(0.5)
    m = chord_metrics(ref, [(0.0, 4.0, "C")], 4.0)
    assert m["chord_root"] == pytest.approx(0.5)


def test_chord_metrics_not_comparable_is_none_not_zero() -> None:
    """mir_eval returns 0 when no reference chord fits the vocabulary; we return None."""
    ref = [(0.0, 2.0, "C:(5)")]            # power chord: not in majmin
    m = chord_metrics(ref, [(0.0, 2.0, "C")], 2.0)
    assert m["chord_majmin"] is None and m["chord_root"] == 1.0


def test_chord_metrics_window_clips_reference() -> None:
    ref = [(0.0, 2.0, "C"), (2.0, 100.0, "G")]
    est = [(0.0, 2.0, "C"), (2.0, 4.0, "G")]
    assert chord_metrics(ref, est, 4.0)["chord_majmin"] == 1.0   # beyond the window ignored


def test_key_metrics_mirex_weights() -> None:
    assert key_metrics("C", "major", "C", "major") == {"key_weighted": 1.0, "key_exact": 1.0}
    assert key_metrics("C", "major", "G", "major")["key_weighted"] == 0.5
    assert key_metrics("A", "minor", "C", "major")["key_weighted"] == 0.3


def test_beat_metrics_half_tempo_signature() -> None:
    ref = list(np.arange(0, 30, 0.5))
    pos = [i % 4 + 1 for i in range(len(ref))]
    m = beat_metrics(ref, pos, ref, ref[::4], 30.0)
    assert m["beat_f"] == 1.0 and m["downbeat_f"] == 1.0
    half = beat_metrics(ref, pos, ref[::2], [], 30.0)["beat_f"]
    assert half == pytest.approx(2 / 3, abs=0.02)     # the 0.667 seen on fast songs


def test_melody_metrics() -> None:
    ref = [Note(start=0.0, end=0.5, pitch=60), Note(start=0.5, end=1.0, pitch=62)]
    assert melody_metrics(ref, ref, 10.0)["melody_onset_f1"] == 1.0
    octave = [n.model_copy(update={"pitch": n.pitch + 12}) for n in ref]
    assert melody_metrics(ref, octave, 10.0)["melody_onset_f1"] == 0.0
    assert melody_metrics(None, ref, 10.0)["melody_onset_f1"] is None    # local melody absent
    assert melody_metrics(ref, [], 10.0)["melody_onset_f1"] == 0.0


# ---------------------------------------------------------------- statistics
def test_bootstrap_is_deterministic_and_brackets_mean() -> None:
    values = [0.2, 0.9, 0.5, 0.7, 0.4, None]
    a, b = bootstrap_mean(values), bootstrap_mean(values)
    assert a == b and a is not None
    assert a.n == 5 and a.lo <= a.mean <= a.hi
    assert bootstrap_mean([None]) is None


def test_paired_delta_uses_common_items_only() -> None:
    d = paired_delta({"a": 0.8, "b": 0.6, "c": 0.9}, {"a": 0.7, "b": 0.5, "x": 0.1})
    assert d is not None and d.n == 2 and d.mean == pytest.approx(0.1)


@pytest.mark.parametrize("mean,lo,hi,verdict", [
    (-0.10, -0.20, 0.05, "fail"),        # hard drop: fails even though CI crosses 0
    (-0.03, -0.05, -0.01, "fail"),       # past min effect and significant
    (-0.03, -0.08, 0.02, "warn"),        # past min effect, not significant
    (0.03, 0.01, 0.05, "improved"),
    (0.01, -0.01, 0.03, "pass"),
])
def test_gate_policy(mean: float, lo: float, hi: float, verdict: str) -> None:
    assert judge(Stat(mean=mean, lo=lo, hi=hi, n=10), GatePolicy()) == verdict


def _run(values: dict[str, float], config_hash: str = "c", quality: str = "gold") -> EvalRun:
    items = [ItemResult(id=k, tags={"label_quality": quality, "difficulty": "synthetic"},
                        metrics={m: v for m in GatePolicy().metrics})
             for k, v in values.items()]
    return EvalRun(run_id="r", name="t", created_at="2026-12-01T00:00:00Z",  # type: ignore[arg-type]
                   git_sha=None, git_dirty=True, config_hash=config_hash, config={},
                   dataset_hash="d", portable=True, max_duration_s=90, items=items,
                   summary=summarize(items))


def test_compare_detects_regression_and_ignores_silver() -> None:
    base = _run({f"i{k}": 0.9 for k in range(8)})
    worse = _run({f"i{k}": 0.8 for k in range(8)})
    assert not compare(worse, base, GatePolicy()).passed
    assert compare(base, base, GatePolicy()).passed
    silver_worse = _run({f"i{k}": 0.1 for k in range(8)}, quality="silver")
    result = compare(silver_worse, base, GatePolicy())
    assert not result.passed and not result.compared_items     # nothing gold to compare


def test_compare_refuses_config_mismatch() -> None:
    with pytest.raises(ConfigMismatch):
        compare(_run({"a": 1.0}, "x"), _run({"a": 1.0}, "y"), GatePolicy())
    assert compare(_run({"a": 1.0}, "x"), _run({"a": 1.0}, "y"), GatePolicy(),
                   allow_config_change=True).config_match is False


# ---------------------------------------------------------------- dataset + CLI
@pytest.fixture
def mini_dataset(tmp_path: Path) -> Path:
    """One synthetic-suite item (regenerable) + one item whose audio is nowhere."""
    from chordscribe.evals.synthetic_suite import write_suite

    full = tmp_path / "full"
    write_suite(full, tmp_path / "audio")
    ds = tmp_path / "ds"
    ds.mkdir()
    shutil.copytree(full / "synth_pop_c_100", ds / "synth_pop_c_100")
    orphan = ds / "orphan"
    shutil.copytree(full / "synth_waltz_d_140", orphan)
    data = json.loads((orphan / "annotation.json").read_text(encoding="utf-8"))
    data["id"], data["audio_recipe"] = "orphan", None
    data["audio"]["filename"] = "missing.wav"
    (orphan / "annotation.json").write_text(json.dumps(data), encoding="utf-8")
    return ds


def test_dataset_resolves_by_hash_or_recipe(mini_dataset: Path, tmp_path: Path) -> None:
    from chordscribe.evals.dataset import load_dataset

    local = {e.item.id: e for e in load_dataset(mini_dataset, [tmp_path / "audio"],
                                                tmp_path / "cache")}
    assert local["synth_pop_c_100"].audio_path is not None
    assert not local["synth_pop_c_100"].regenerated            # found by filename + sha256
    assert local["orphan"].skip_reason and "not found" in local["orphan"].skip_reason
    portable = {e.item.id: e for e in load_dataset(mini_dataset, [], tmp_path / "cache",
                                                   portable=True)}
    assert portable["synth_pop_c_100"].regenerated
    assert portable["orphan"].skip_reason == "not portable (no audio recipe)"


def test_eval_cli_gate_end_to_end(mini_dataset: Path, tmp_path: Path,
                                  monkeypatch: pytest.MonkeyPatch) -> None:
    from chordscribe.cli import app

    monkeypatch.setenv("CHORDSCRIBE_CACHE_DIR", str(tmp_path / "cache"))
    common = ["eval", "--dataset", str(mini_dataset), "--portable", "--config",
              "data/evals/ci.toml", "--out", str(tmp_path / "out"), "--history",
              str(tmp_path / "h.sqlite"), "--baseline", str(tmp_path / "baseline.json")]
    runner = CliRunner()
    first = runner.invoke(app, [*common, "--update-baseline"])
    assert first.exit_code == 0, first.output
    same = runner.invoke(app, [*common, "--gate"])
    assert same.exit_code == 0, same.output
    assert "passed" in same.output

    # Simulate a regression by inflating the baseline's numbers.
    base = json.loads((tmp_path / "baseline.json").read_text(encoding="utf-8"))
    for item in base["items"]:
        item["metrics"] = {k: (1.0 if v is not None else None) for k, v in item["metrics"].items()}
    (tmp_path / "baseline.json").write_text(json.dumps(base), encoding="utf-8")
    worse = runner.invoke(app, [*common, "--gate"])
    assert worse.exit_code == 1, worse.output
    assert "FAILED" in worse.output

    from chordscribe.evals.store import connect, list_runs

    with connect(tmp_path / "h.sqlite") as conn:
        assert len(list_runs(conn)) == 3


@pytest.mark.slow
def test_metamorphic_transposition_consistency(mini_dataset: Path, tmp_path: Path) -> None:
    from chordscribe.config import PipelineConfig
    from chordscribe.evals.dataset import load_dataset
    from chordscribe.evals.metamorphic import transposition_consistency

    cfg = PipelineConfig.from_toml(Path("data/evals/ci.toml")).model_copy(
        update={"cache_dir": tmp_path / "cache"})
    ei = next(e for e in load_dataset(mini_dataset, [], tmp_path / "cache", portable=True)
              if e.audio_path)
    assert ei.audio_path is not None
    res = transposition_consistency(ei.audio_path, cfg, [2])
    assert res[0]["key_consistent"] and res[0]["chord_agreement"] > 0.8


def test_audio_index_handles_glob_metacharacters(tmp_path: Path) -> None:
    """Regression: a real MV filename contains '[ 官方MV ]', which rglob read as a pattern."""
    from chordscribe.evals.dataset import AudioIndex
    from chordscribe.pipeline.audio_io import sha256_file

    f = tmp_path / "sub" / "美丽的神话 [ 官方MV ] · 2Audio.ts"
    f.parent.mkdir()
    f.write_bytes(b"not really video")
    index = AudioIndex(tmp_path / "idx.json")
    assert index.find(f.name, sha256_file(f), [tmp_path]) == f
