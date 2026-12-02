"""Phase 2: tempo maps and alignment accuracy against known ground truth."""

from pathlib import Path

import numpy as np
import pytest

from chordscribe.annotations import alignment
from chordscribe.annotations.examples import ode_to_joy
from chordscribe.annotations.models import ScoreData, TempoMap
from chordscribe.annotations.score_io import extract_score


@pytest.fixture(scope="module")
def otj(tmp_path_factory: pytest.TempPathFactory) -> ScoreData:
    p = tmp_path_factory.mktemp("scores") / "otj.musicxml"
    ode_to_joy().write("musicxml", fp=str(p))
    return extract_score(p)


def test_seconds_from_marks_with_tempo_change() -> None:
    marks = [(0.0, 120.0), (4.0, 60.0)]          # 0.5 s/quarter, then 1 s/quarter
    t = alignment.seconds_from_marks(np.array([0.0, 2.0, 4.0, 6.0]), marks)
    assert t.tolist() == pytest.approx([0.0, 1.0, 2.0, 4.0])


def test_tempo_map_interpolates_and_extrapolates() -> None:
    tm = TempoMap(anchors_ql=[0.0, 1.0, 2.0], anchors_s=[1.0, 1.5, 2.5])
    assert tm.to_seconds([0.5, 1.5, -1.0, 3.0]).tolist() == pytest.approx([1.25, 2.0, 0.5, 3.5])


def test_score_and_fixed_maps(otj: ScoreData) -> None:
    sm = alignment.score_tempo_map(otj)              # 100 BPM
    assert sm.to_seconds([4.0])[0] == pytest.approx(2.4)
    fm = alignment.fixed_tempo_map(otj, bpm=60, offset_s=2.0)
    assert fm.to_seconds([0.0, 4.0]).tolist() == pytest.approx([2.0, 6.0])


@pytest.mark.parametrize("factor,fix", [(1, "none"), (2, "halve"), (0.5, "doubled")])
def test_beats_map_corrects_tempo_octave(otj: ScoreData, factor: float, fix: str) -> None:
    """Tracker beats at the right tempo, double tempo or half tempo all give the same map."""
    true = 3.0 + np.arange(40) * 0.6                 # true beats, bar 1 at 3.0 s
    period = 0.6 / factor
    detected = 3.0 - 6 * period + np.arange(int(40 * factor) + 12) * period
    tm, quality, params = alignment.beats_tempo_map(otj, detected.tolist(), anchor_time_s=3.0)
    assert params["tempo_octave_fix"] == fix
    got = tm.to_seconds([b.onset_ql for b in otj.beats])
    assert np.max(np.abs(got - true[: len(otj.beats)])) < 1e-6
    assert quality == pytest.approx(1.0)


def _rubato_map(otj: ScoreData) -> TempoMap:
    """A 'performance': starts at 1.3 s, tempo wanders +-15% (smooth), with a ritardando."""
    qls = np.array([b.onset_ql for b in otj.beats] + [otj.end_ql])
    rng = np.random.default_rng(7)
    base = 0.6 * (1 + 0.15 * np.sin(qls / 3.0) + 0.03 * rng.standard_normal(len(qls)))
    base[-6:] *= np.linspace(1.0, 1.6, 6)            # ritardando at the end
    secs = 1.3 + np.concatenate([[0.0], np.cumsum(base[:-1] * np.diff(qls))])
    return TempoMap(anchors_ql=qls.tolist(), anchors_s=secs.tolist())


def test_dtw_recovers_rubato_beat_times(otj: ScoreData) -> None:
    """Accuracy budget for ADR-021: median beat error < 30 ms, worst < 100 ms."""
    true_map = _rubato_map(otj)
    # different timbre assignment than the reference render, so it's not a trivial match
    swapped = otj.model_copy(update={"melody": otj.harmony, "harmony": otj.melody})
    performance = alignment.render_score(swapped, true_map)
    tm, quality, params = alignment.dtw_tempo_map(otj, performance)

    qls = [b.onset_ql for b in otj.beats]
    err = np.abs(tm.to_seconds(qls) - true_map.to_seconds(qls))
    assert np.median(err) < 0.03, (np.median(err), params)
    assert err.max() < 0.10, err.max()
    assert quality > 0.7


@pytest.mark.slow
def test_musescore_render_self_check(tmp_path: Path) -> None:
    from chordscribe.annotations.annotate import AnnotateOptions, annotate
    from chordscribe.pipeline.score import find_musescore

    if find_musescore() is None:
        pytest.skip("MuseScore not installed")
    score = tmp_path / "otj.musicxml"
    ode_to_joy().write("musicxml", fp=str(score))
    item, _ = annotate(score, AnnotateOptions(render=tmp_path / "otj_ms.wav",
                                              renderer="musescore", out_root=tmp_path))
    params = item.alignment.params
    assert params["beats_within_100ms"] >= 0.8, params      # follows the notated tempo
    assert abs(params["offset_s"]) < 0.3, params            # a small constant lead-in at most
    assert item.beats[0] == pytest.approx(params["offset_s"], abs=1e-3)


def test_beat_refinement_fixes_dtw_jitter(otj: ScoreData) -> None:
    """Coarse map with +-120 ms jitter + accurate tracked beats (double-time, with a missing
    beat and a spurious one) -> refined beats match the truth; unsnappable beats keep DTW."""
    true = alignment.score_tempo_map(otj)
    qls = [b.onset_ql for b in otj.beats]
    t_true = true.to_seconds(qls)
    rng = np.random.default_rng(3)
    jitter = rng.uniform(-0.12, 0.12, len(t_true))
    coarse = TempoMap(anchors_ql=qls, anchors_s=(t_true + jitter).tolist())
    tracked = np.sort(np.concatenate([t_true, t_true[:-1] + 0.3]))     # double-time
    tracked = np.delete(tracked, 10)                                   # one missed beat
    tracked = np.append(tracked, t_true[20] + 0.21)                    # one spurious onset
    refined, snapped = alignment.refine_with_beats(otj, coarse, tracked.tolist())
    err = np.abs(refined.to_seconds(qls) - t_true)
    assert snapped > 0.85
    assert np.median(err) < 0.005
    assert np.mean(err < 0.02) > 0.85


def test_shift_tempo_map() -> None:
    tm = TempoMap(anchors_ql=[0.0, 1.0], anchors_s=[0.0, 0.5])
    assert alignment.shift_tempo_map(tm, 0.07).to_seconds([0.0, 1.0]).tolist() == \
        pytest.approx([0.07, 0.57])


def test_render_offset_is_estimated_and_applied(otj: ScoreData, tmp_path: Path) -> None:
    """A render of the score that starts 120 ms late (encoder padding / player lead-in):
    `--align score` must estimate the delay and shift the labels (F-13)."""
    from chordscribe.annotations.annotate import AnnotateOptions, annotate
    from chordscribe.annotations.examples import ode_to_joy
    from chordscribe.pipeline.audio_io import save_wav

    delay = 0.12
    y = alignment.render_score(otj, alignment.score_tempo_map(otj))
    delayed = np.concatenate([np.zeros(int(delay * alignment.ALIGN_SR), dtype=np.float32), y])
    wav = tmp_path / "late_render.wav"
    save_wav(wav, delayed, alignment.ALIGN_SR)

    offset, share, _ = alignment.estimate_render_offset(otj, delayed)
    assert offset == pytest.approx(delay, abs=0.03)
    assert share > 0.9

    score = tmp_path / "otj.musicxml"
    ode_to_joy().write("musicxml", fp=str(score))
    item, _ = annotate(score, AnnotateOptions(audio=wav, align="score", out_root=tmp_path / "a"))
    assert item.alignment.method == "score"
    assert item.alignment.params["offset_s"] == pytest.approx(delay, abs=0.03)
    assert item.beats[0] == pytest.approx(delay, abs=0.03)       # labels shifted, not at 0
    assert item.chords[1].start == pytest.approx(2.4 + delay, abs=0.03)
