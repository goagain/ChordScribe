import numpy as np
import pytest

from chordscribe.config import ChordConfig, RhythmConfig
from chordscribe.pipeline.base import Storage
from chordscribe.pipeline.chords import (
    ChordStage,
    build_templates,
    emission_probs,
    segments_from_states,
    viterbi_decode,
)
from chordscribe.pipeline.models import ChordInput, RhythmInput
from chordscribe.pipeline.rhythm import RhythmStage
from chordscribe.synth import GroundTruth, SynthSong, render
from chordscribe.theory import Chord
from tests.conftest import run_stage, wav_ref


def _chroma_for(label: str, noise: float = 0.0, rng: np.random.Generator | None = None
                ) -> np.ndarray:
    v = np.full(12, 0.05)
    for pc in Chord.parse(label).pitch_classes:
        v[pc] = 1.0
    if noise and rng is not None:
        v = np.clip(v + rng.normal(0, noise, 12), 0, None)
    return v


def test_templates_shape_and_no_chord_last() -> None:
    chords, t = build_templates("majmin")
    assert t.shape == (25, 12)
    assert chords[-1].is_no_chord
    assert np.allclose(np.linalg.norm(t, axis=1), 1.0)
    chords7, t7 = build_templates("sevenths")
    assert t7.shape == (6 * 12 + 1, 12)


@pytest.mark.parametrize("label", ["C", "A:min", "F#", "Bb:min"])
def test_clean_chroma_gives_correct_argmax(label: str) -> None:
    chords, t = build_templates("majmin")
    probs = emission_probs(_chroma_for(label)[:, None], t, temperature=0.06)
    assert chords[int(probs[:, 0].argmax())].to_harte() == Chord.parse(label).to_harte()


def test_sevenths_vocab_distinguishes_dominant_seventh() -> None:
    chords, t = build_templates("sevenths")
    probs = emission_probs(_chroma_for("G:7")[:, None], t, temperature=0.06)
    assert chords[int(probs[:, 0].argmax())].to_harte() == "G:7"


def test_silent_beats_become_no_chord() -> None:
    chords, t = build_templates("majmin")
    chroma = np.stack([_chroma_for("C"), _chroma_for("C")], axis=1)
    probs = emission_probs(chroma, t, 0.06, silent=np.array([False, True]))
    assert chords[int(probs[:, 1].argmax())].is_no_chord


def test_viterbi_smooths_isolated_noise() -> None:
    """A single noisy beat inside a stable chord should not create a 1-beat chord."""
    rng = np.random.default_rng(0)
    chords, t = build_templates("majmin")
    labels = ["C"] * 8 + ["G"] * 8
    chroma = np.stack([_chroma_for(lab, 0.15, rng) for lab in labels], axis=1)
    chroma[:, 4] = _chroma_for("E:min")  # an outlier beat
    probs = emission_probs(chroma, t, 0.06)
    states = viterbi_decode(probs, 0.85)
    decoded = [chords[s].to_harte() for s in states]
    assert decoded == labels


def test_segments_merge_and_report_confidence_and_alternatives() -> None:
    chords, t = build_templates("majmin")
    labels = ["C"] * 4 + ["A:min"] * 4
    chroma = np.stack([_chroma_for(lab) for lab in labels], axis=1)
    probs = emission_probs(chroma, t, 0.06)
    states = viterbi_decode(probs, 0.85)
    bounds = np.arange(9) * 0.5
    segs = segments_from_states(states, probs, bounds, chords, top_k=3)
    assert [s.label for s in segs] == ["C", "A:min"]
    assert segs[0].start == 0.0 and segs[0].end == 2.0 and segs[1].end == 4.0
    assert all(0 < s.confidence <= 1 for s in segs)
    assert len(segs[0].alternatives) == 3
    # the relative minor / mediant chords share two notes with C: plausible alternatives
    assert {"A:min", "E:min"} & {a.label for a in segs[0].alternatives}


def test_inversion_from_bass_chroma() -> None:
    chords, t = build_templates("majmin")
    chroma = np.stack([_chroma_for("C")] * 2, axis=1)
    probs = emission_probs(chroma, t, 0.06)
    states = viterbi_decode(probs, 0.85)
    bass = np.zeros((12, 2))
    bass[4] = 1.0     # E in the bass
    bass[0] = 0.2
    segs = segments_from_states(states, probs, np.array([0.0, 1.0, 2.0]), chords, bass=bass)
    assert segs[0].label == "C/3"


def _overlap_accuracy(pred: list[tuple[float, float, str]],
                      truth: list[tuple[float, float, str]]) -> float:
    """Fraction of ground-truth time where the predicted label matches (simple CSR)."""
    total = sum(e - s for s, e, _ in truth)
    good = 0.0
    for ts, te, tl in truth:
        for ps, pe, pl in pred:
            if pl == tl:
                good += max(0.0, min(te, pe) - max(ts, ps))
    return good / total


def _run_chords(storage: Storage, y: np.ndarray, vocab: str = "majmin") -> list:
    ref = wav_ref(storage, "song.wav", y, 22050)
    grid = run_stage(RhythmStage(RhythmConfig()), RhythmInput(audio=ref), storage)
    seq = run_stage(ChordStage(ChordConfig(vocabulary=vocab)),  # type: ignore[arg-type]
                    ChordInput(audio=[ref], is_mixture=True, beats=grid), storage)
    return [(s.start, s.end, s.label) for s in seq.segments]


def test_chord_stage_on_demo_song(storage: Storage,
                                  demo_render: tuple[np.ndarray, GroundTruth]) -> None:
    y, truth = demo_render
    pred = _run_chords(storage, y)
    assert _overlap_accuracy(pred, truth.chords) >= 0.9


@pytest.mark.slow
def test_chord_stage_on_sevenths_progression(storage: Storage) -> None:
    song = SynthSong(chords=[("D:min7", 4), ("G:7", 4), ("C:maj7", 4), ("A:7", 4)] * 2,
                     melody=[(None, 32)], bpm=96)
    y, truth = render(song)
    pred = _run_chords(storage, y, vocab="sevenths")
    assert _overlap_accuracy(pred, truth.chords) >= 0.75
