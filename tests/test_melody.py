import numpy as np
import pytest

from chordscribe.config import MelodyConfig
from chordscribe.pipeline.base import Storage
from chordscribe.pipeline.melody import MelodyStage, segment_notes
from chordscribe.pipeline.models import MelodyInput, Stems
from chordscribe.synth import GroundTruth
from chordscribe.theory import midi_to_hz
from tests.conftest import run_stage, wav_ref

HOP = 0.01


def _curve(segments: list[tuple[float, float | None]]) -> tuple[np.ndarray, np.ndarray,
                                                                  np.ndarray]:
    """[(duration_s, midi or None)] -> times, f0, voiced_prob at 10 ms hop."""
    f0: list[float] = []
    for dur, midi in segments:
        n = int(round(dur / HOP))
        f0 += [midi_to_hz(midi) if midi is not None else 0.0] * n
    f0_arr = np.array(f0)
    times = np.arange(len(f0_arr)) * HOP
    return times, f0_arr, (f0_arr > 0).astype(float) * 0.9


def test_segment_basic_notes_and_rests() -> None:
    t, f0, p = _curve([(0.5, 60), (0.2, None), (0.5, 64), (0.5, 67)])
    notes = segment_notes(t, f0, p)
    assert [n.pitch for n in notes] == [60, 64, 67]
    assert notes[0].start == pytest.approx(0.0)
    assert notes[0].end == pytest.approx(0.5, abs=0.02)
    assert notes[1].start == pytest.approx(0.7, abs=0.02)
    assert notes[2].start == pytest.approx(1.2, abs=0.03)


def test_vibrato_and_short_blips_do_not_split_notes() -> None:
    t, f0, p = _curve([(1.0, 62)])
    midi = 62 + 0.3 * np.sin(2 * np.pi * 5.5 * t)       # +-30 cents vibrato
    f0 = 440.0 * 2 ** ((midi - 69) / 12)
    f0[40:43] = 440.0 * 2 ** ((74 - 69) / 12)            # 30 ms octave blip
    notes = segment_notes(t, f0, p)
    assert [n.pitch for n in notes] == [62]


def test_dropout_merges_same_pitch() -> None:
    t, f0, p = _curve([(0.4, 65), (0.01, None), (0.4, 65)])
    assert len(segment_notes(t, f0, p)) == 1


def test_low_voicing_probability_is_ignored() -> None:
    t, f0, p = _curve([(0.5, 60)])
    assert segment_notes(t, f0, p * 0.3, voicing_threshold=0.5) == []


def test_pyin_stage_on_clean_melody(storage: Storage,
                                    melody_only_render: tuple[np.ndarray, GroundTruth]) -> None:
    y, truth = melody_only_render
    ref = wav_ref(storage, "melody.wav", y, 22050)
    mel = run_stage(MelodyStage(MelodyConfig()), MelodyInput(audio=ref), storage)
    assert mel.f0_path is not None
    hits = sum(any(abs(n.start - s) < 0.08 and n.pitch == m for n in mel.notes)
               for s, _, m in truth.notes)
    assert hits / len(truth.notes) >= 0.85
    assert len(mel.notes) <= len(truth.notes) * 1.3   # no heavy over-segmentation


def test_melody_source_selection() -> None:
    from chordscribe.pipeline.models import AudioRef

    def ref(n: str) -> AudioRef:
        return AudioRef(path=n, sha256=n, sample_rate=1, channels=1, duration_s=1)

    mix = ref("mix")
    sep = Stems(mixture=mix, vocals=ref("voc"), other=ref("oth"), bass=ref("bas"),
                drums=ref("drm"), separated=True, backend="demucs")
    assert sep.melody_source().path == "voc"
    assert sep.melody_source("other").path == "oth"
    assert sep.melody_source("mixture").path == "mix"
    unsep = Stems(mixture=mix, separated=False, backend="passthrough")
    assert unsep.melody_source("other").path == "mix"
    assert [a.path for a in sep.harmonic()] == ["bas", "oth"]


def test_chords_listen_to_the_mix_by_default_melody_to_vocals() -> None:
    """ADR-040: chords/key from the full mix (HPSS) even when separated; stems on request."""
    from chordscribe.config import ChordConfig, PipelineConfig
    from chordscribe.pipeline.models import AudioRef
    from chordscribe.pipeline.runner import harmonic_source

    def ref(n: str) -> AudioRef:
        return AudioRef(path=n, sha256=n, sample_rate=1, channels=1, duration_s=1)

    stems = Stems(mixture=ref("mix"), vocals=ref("voc"), other=ref("oth"), bass=ref("bas"),
                  drums=ref("drm"), separated=True, backend="demucs")
    audio, is_mix = harmonic_source(stems, PipelineConfig())
    assert [a.path for a in audio] == ["mix"] and is_mix
    assert stems.melody_source().path == "voc"
    cfg = PipelineConfig(chords=ChordConfig(source="stems"))
    audio, is_mix = harmonic_source(stems, cfg)
    assert [a.path for a in audio] == ["bas", "oth"] and not is_mix
