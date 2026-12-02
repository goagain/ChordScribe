from pathlib import Path
from typing import Any

import pytest

from chordscribe.cache import StageCache, cache_key
from chordscribe.pipeline.base import Stage, StageContext, Storage
from chordscribe.pipeline.models import AudioRef, KeyInput
from chordscribe.pipeline.runner import StageRunner


def _ref(path: str, sha: str = "abc") -> AudioRef:
    return AudioRef(path=path, sha256=sha, sample_rate=44100, channels=2, duration_s=10.0)


def test_key_ignores_paths_but_not_content() -> None:
    a = KeyInput(audio=[_ref("x/a.wav")], is_mixture=True)
    b = KeyInput(audio=[_ref("elsewhere/renamed.wav")], is_mixture=True)
    c = KeyInput(audio=[_ref("x/a.wav", sha="different")], is_mixture=True)
    assert cache_key("key", "1", {}, a) == cache_key("key", "1", {}, b)
    assert cache_key("key", "1", {}, a) != cache_key("key", "1", {}, c)


def test_key_changes_with_version_and_config() -> None:
    inp = KeyInput(audio=[_ref("a.wav")], is_mixture=True)
    base = cache_key("key", "1", {"hpss": True}, inp)
    assert base != cache_key("key", "2", {"hpss": True}, inp)
    assert base != cache_key("key", "1", {"hpss": False}, inp)


class CountingStage(Stage[KeyInput, AudioRef]):
    """Writes an artifact and counts real executions."""

    name = "counting"
    version = "1"
    output_model = AudioRef

    def __init__(self) -> None:
        self.calls = 0

    def config_fingerprint(self) -> dict[str, Any]:
        return {}

    def run(self, inp: KeyInput, ctx: StageContext) -> AudioRef:
        self.calls += 1
        ctx.artifact_path("art.txt").write_text("hello", encoding="utf-8")
        return _ref(ctx.artifact_ref("art.txt"))


def test_runner_hits_cache_and_artifact_paths_stay_valid(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "cache")
    stage = CountingStage()
    inp = KeyInput(audio=[_ref("a.wav")], is_mixture=True)

    first = StageRunner(storage=storage, device="cpu").run(stage, inp)
    runner2 = StageRunner(storage=storage, device="cpu")
    second = runner2.run(stage, inp)

    assert stage.calls == 1
    assert runner2.runs[0].cache_hit
    assert first == second
    # stored path is relative and resolves to the committed artifact
    assert not Path(second.path).is_absolute()
    assert storage.resolve(second.path).read_text(encoding="utf-8") == "hello"


def test_force_recomputes(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "cache")
    stage = CountingStage()
    inp = KeyInput(audio=[_ref("a.wav")], is_mixture=True)
    StageRunner(storage=storage, device="cpu").run(stage, inp)
    StageRunner(storage=storage, device="cpu", force=True).run(stage, inp)
    assert stage.calls == 2


def test_failed_stage_leaves_no_entry(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "cache")

    class Boom(CountingStage):
        name = "boom"

        def run(self, inp: KeyInput, ctx: StageContext) -> AudioRef:
            ctx.artifact_path("partial.txt").write_text("x", encoding="utf-8")
            raise RuntimeError("fail")

    inp = KeyInput(audio=[_ref("a.wav")], is_mixture=True)
    with pytest.raises(RuntimeError):
        StageRunner(storage=storage, device="cpu").run(Boom(), inp)
    stage_dir = storage.root / "boom"
    assert not any(p.name == "output.json" for p in stage_dir.rglob("*"))
    assert not any(".tmp-" in p.name for p in stage_dir.rglob("*"))


def test_corrupt_entry_is_a_miss(tmp_path: Path) -> None:
    cache = StageCache(tmp_path)
    entry = cache.entry_dir("s", "ab" * 32)
    entry.mkdir(parents=True)
    (entry / "output.json").write_text("{not json", encoding="utf-8")
    assert cache.load("s", "ab" * 32, AudioRef) is None


def test_every_contract_with_computed_fields_round_trips() -> None:
    """Regression: BeatGrid.downbeats (computed) used to break cache loads under extra=forbid."""
    from chordscribe.pipeline.models import BeatGrid, TimeSignature

    grid = BeatGrid(beats=[0.5, 1.0, 1.5, 2.0], beat_positions=[1, 2, 3, 4], tempo_bpm=120.0,
                    time_signature=TimeSignature(), confidence=0.9, backend="t")
    dumped = grid.model_dump_json()
    assert '"downbeats"' in dumped
    assert BeatGrid.model_validate_json(dumped) == grid


def test_cache_hit_reports_producing_device(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "cache")
    stage = CountingStage()
    inp = KeyInput(audio=[_ref("a.wav")], is_mixture=True)
    StageRunner(storage=storage, device="cuda").run(stage, inp)   # resource=cpu -> "cpu"
    r = StageRunner(storage=storage, device="mps")
    r.run(stage, inp)
    assert r.runs[0].cache_hit and r.runs[0].device == "cpu"
