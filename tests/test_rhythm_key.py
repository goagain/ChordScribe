import numpy as np
import pytest

from chordscribe.config import KeyConfig, RhythmConfig
from chordscribe.pipeline.base import Storage
from chordscribe.pipeline.key import KK_MAJOR, KK_MINOR, KeyStage, estimate_key
from chordscribe.pipeline.models import KeyInput, RhythmInput
from chordscribe.pipeline.rhythm import RhythmStage, infer_downbeats
from chordscribe.synth import GroundTruth
from tests.conftest import run_stage, wav_ref


# ---------------------------------------------------------------- downbeat inference
@pytest.mark.parametrize("meter,phase", [(4, 0), (4, 1), (4, 3), (3, 0), (3, 2)])
def test_infer_downbeats_recovers_meter_and_phase(meter: int, phase: int) -> None:
    rng = np.random.default_rng(1)
    accents = rng.normal(0, 0.3, 48)
    accents[phase::meter] += 2.0
    m, p, conf = infer_downbeats(accents, (3, 4))
    assert (m, p) == (meter, phase)
    assert conf > 0


def test_infer_downbeats_too_short_defaults_to_4_4() -> None:
    assert infer_downbeats(np.ones(5)) == (4, 0, 0.0)


def test_rhythm_stage_on_synthetic_song(storage: Storage,
                                         demo_render: tuple[np.ndarray, GroundTruth]) -> None:
    y, truth = demo_render
    ref = wav_ref(storage, "demo.wav", y, 22050)
    grid = run_stage(RhythmStage(RhythmConfig()), RhythmInput(audio=ref), storage)

    assert grid.tempo_bpm == pytest.approx(truth.tempo_bpm, rel=0.03)
    assert grid.time_signature.numerator == 4
    # most true beats have a detected beat within 70 ms
    matched = sum(min(abs(b - t) for b in grid.beats) < 0.07 for t in truth.beats)
    assert matched / len(truth.beats) >= 0.9
    # detected downbeats land on true downbeats
    hits = sum(min(abs(d - t) for t in truth.downbeats) < 0.07 for d in grid.downbeats)
    assert hits / len(grid.downbeats) >= 0.8


# ---------------------------------------------------------------- key
@pytest.mark.parametrize("tonic,mode,profile", [(0, "major", KK_MAJOR), (9, "minor", KK_MINOR),
                                                (3, "major", KK_MAJOR), (6, "minor", KK_MINOR)])
def test_estimate_key_on_ideal_profiles(tonic: int, mode: str, profile: np.ndarray) -> None:
    t, m, scores, conf = estimate_key(np.roll(profile, tonic))
    assert (t, m) == (tonic, mode)
    assert len(scores) == 24
    assert conf > 0


def test_key_stage_on_synthetic_song(storage: Storage,
                                     demo_render: tuple[np.ndarray, GroundTruth]) -> None:
    y, _ = demo_render
    ref = wav_ref(storage, "demo.wav", y, 22050)
    est = run_stage(KeyStage(KeyConfig()), KeyInput(audio=[ref], is_mixture=True), storage)
    assert est.label == "C major"
    # relative minor should be the runner-up family, scored but lower
    assert est.scores["C major"] > est.scores["A minor"]
