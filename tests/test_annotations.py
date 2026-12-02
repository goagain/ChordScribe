"""Phase 2: score normalization, chord labels, item files."""

from pathlib import Path

import numpy as np
import pytest
from music21 import bar, harmony, meter, note, stream

from chordscribe.annotations.annotate import AnnotateOptions, annotate, load_item
from chordscribe.annotations.chord_infer import (
    best_chord,
    infer_chords,
    running_bass,
    window_profile,
    windows,
)
from chordscribe.annotations.examples import (
    EXPANDED_MEASURES,
    expected_concert_chords,
    expected_concert_melody,
    ode_to_joy,
)
from chordscribe.annotations.lab_io import fill_gaps, read_beats, read_lab
from chordscribe.annotations.models import ScoreBeat, ScoreNote
from chordscribe.annotations.score_io import beat_timeline, chord_symbol_to_harte, extract_score


@pytest.fixture(scope="module")
def otj_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    p = tmp_path_factory.mktemp("scores") / "ode_to_joy.musicxml"
    ode_to_joy().write("musicxml", fp=str(p))
    return p


@pytest.fixture(scope="module")
def otj_symbols_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    p = tmp_path_factory.mktemp("scores") / "ode_to_joy_symbols.musicxml"
    ode_to_joy(with_chord_symbols=True).write("musicxml", fp=str(p))
    return p


def _n(onset: float, dur: float, pitch: int) -> ScoreNote:
    return ScoreNote(onset_ql=onset, duration_ql=dur, pitch=pitch, part="p")


def _beats(n_bars: int, meter_n: int = 4) -> list[ScoreBeat]:
    return [ScoreBeat(onset_ql=float(i), position=i % meter_n + 1, measure=i // meter_n + 1)
            for i in range(n_bars * meter_n)]


# ---------------------------------------------------------------- chord inference units
def test_windows_beat_and_half_bar() -> None:
    beats = _beats(2)
    assert len(windows(beats, 8.0, 4, "beat")) == 8
    assert [(a, b) for a, b, _ in windows(beats, 8.0, 4, "half_bar")] == [
        (0, 2), (2, 4), (4, 6), (6, 8)]
    b3 = _beats(2, 3)
    assert [(a, b) for a, b, _ in windows(b3, 6.0, 3, "half_bar")] == [(0, 3), (3, 6)]


def test_window_profile_weights_by_overlap() -> None:
    w, low = window_profile([_n(0, 1, 48), _n(0.5, 2, 64), _n(3, 1, 67)], 0.0, 1.0)
    assert w[0] == 1.0 and w[4] == 0.5 and w[7] == 0.0
    assert low == 48


def test_running_bass_carries_over_upper_chords() -> None:
    # C3 bass, then only upper notes, then G2: bass C, C, G; a rest clears it
    assert running_bass([48, 64, 43, None, 67]) == [0, 0, 7, None, 7]


@pytest.mark.parametrize("pcs,bass,label", [
    ({0: 1, 4: 1, 7: 1}, 0, "C"),
    ({9: 1, 0: 1, 4: 1}, 9, "A:min"),
    ({7: 1, 11: 1, 2: 1, 5: 1}, 7, "G:7"),
    ({0: 1, 4: 1, 7: 1}, 4, "C/3"),                 # inversion from the bass
    ({0: 1, 4: 1, 7: 1, 9: 1}, 0, "C"),             # C6 with C bass -> C (bass decides)
    ({0: 1, 4: 1, 7: 1, 9: 1}, 9, "A:min7"),        # same notes, A bass -> Am7
    ({11: 1, 2: 1, 5: 1, 9: 1}, 11, "B:hdim7"),
])
def test_best_chord(pcs: dict[int, float], bass: int, label: str) -> None:
    w = np.zeros(12)
    for pc, v in pcs.items():
        w[pc] = v
    chord, conf = best_chord(w, bass)
    assert chord.to_harte() == label
    assert 0.0 <= conf <= 1.0


def test_boom_chick_changes_on_the_downbeat() -> None:
    """Bass on 1, chord on 2: the change must land on beat 1, in root position."""
    notes = []
    for bar_i, (bass, upper) in enumerate([(48, (64, 67, 72)), (43, (62, 67, 71))]):
        for half in (0, 2):
            t = bar_i * 4 + half
            notes.append(_n(t, 1, bass))
            notes += [_n(t + 1, 1, p) for p in upper]
    chords = infer_chords(notes, _beats(2), 8.0, 4)
    assert [(c.onset_ql, c.label) for c in chords] == [(0.0, "C"), (4.0, "G")]


def test_walking_bass_approach_tone_does_not_pull_next_chord_early() -> None:
    # Bar 1: C chord on beat 1, walking E-F-A on beats 2-4 (A fits the next F chord);
    # bar 2: F chord.
    notes = [_n(0, 1, 48), _n(0, 1, 64), _n(0, 1, 67), _n(1, 1, 52), _n(2, 1, 53),
             _n(3, 1, 57), _n(4, 4, 53), _n(4, 4, 69), _n(4, 4, 72)]
    chords = infer_chords(notes, _beats(2), 8.0, 4)
    assert chords[0].label == "C" and chords[1].onset_ql == 4.0 and chords[1].label == "F"


def test_rests_become_no_chord() -> None:
    chords = infer_chords([_n(0, 2, 48), _n(0, 2, 64), _n(0, 2, 67)], _beats(1), 4.0, 4)
    assert [c.label for c in chords] == ["C", "N"]
    assert all(c.source == "inferred" for c in chords)


# ---------------------------------------------------------------- explicit symbols
@pytest.mark.parametrize("figure,label", [
    ("C", "C"), ("Am", "A:min"), ("G7", "G:7"), ("Bm7b5", "B:hdim7"),   # music21 kind is wrong
    ("Cadd9", "C:maj(2)"), ("C/E", "C/3"), ("B-maj7", "Bb:maj7"), ("Cm6", "C:min6"),
])
def test_chord_symbol_to_harte_uses_pitch_classes(figure: str, label: str) -> None:
    assert chord_symbol_to_harte(harmony.ChordSymbol(figure)) == label


def test_no_chord_symbol() -> None:
    assert chord_symbol_to_harte(harmony.NoChord()) == "N"


# ---------------------------------------------------------------- score normalization
def test_extract_example_infers_correct_chords(otj_path: Path) -> None:
    d = extract_score(otj_path)
    assert d.measure_sequence == EXPANDED_MEASURES
    assert d.melody_part == "Alto Saxophone" and d.harmony_part == "Piano"
    assert (d.key_tonic, d.key_mode) == ("C", "major")      # concert key, not sax's A major
    assert [(n.onset_ql, n.duration_ql, n.pitch) for n in d.melody] == expected_concert_melody()
    got = [(c.onset_ql, c.onset_ql + c.duration_ql, c.label) for c in d.chords]
    assert got == expected_concert_chords()
    assert all(c.source == "inferred" for c in d.chords)
    assert len(d.beats) == 32 and d.end_ql == 32.0


def test_explicit_symbols_in_transposing_part_are_concert(otj_symbols_path: Path) -> None:
    d = extract_score(otj_symbols_path)
    got = [(c.onset_ql, c.onset_ql + c.duration_ql, c.label) for c in d.chords]
    assert got == expected_concert_chords()
    assert all(c.source == "explicit" for c in d.chords)


def test_chords_from_symbols_requires_symbols(otj_path: Path) -> None:
    from chordscribe.annotations.score_io import ScoreError

    with pytest.raises(ScoreError):
        extract_score(otj_path, chords_from="symbols")


def test_beat_timeline_pickup_and_meter_change() -> None:
    part = stream.Part()
    m0 = stream.Measure(number=0)            # one-beat pickup in 3/4
    m0.insert(0, meter.TimeSignature("3/4"))
    m0.append(note.Note("C4", quarterLength=1))
    m1 = stream.Measure(number=1)
    m1.append(note.Note("D4", quarterLength=3))
    m2 = stream.Measure(number=2)            # 6/8: two dotted-quarter beats
    m2.insert(0, meter.TimeSignature("6/8"))
    m2.append(note.Note("E4", quarterLength=3))
    m2.rightBarline = bar.Barline("final")
    for m in (m0, m1, m2):
        part.append(m)
    beats, end, ts = beat_timeline(part)
    assert [(b.onset_ql, b.position) for b in beats] == [
        (0.0, 3), (1.0, 1), (2.0, 2), (3.0, 3), (4.0, 1), (5.5, 2)]
    assert end == 7.0 and str(ts) == "3/4"


# ---------------------------------------------------------------- lab I/O
def test_fill_gaps_merges_and_pads() -> None:
    segs = [(1.0, 2.0, "C"), (2.0, 3.0, "C"), (3.5, 4.0, "G")]
    assert fill_gaps(segs, end=5.0) == [(0.0, 1.0, "N"), (1.0, 3.0, "C"), (3.0, 3.5, "N"),
                                        (3.5, 4.0, "G"), (4.0, 5.0, "N")]


# ---------------------------------------------------------------- end to end
def test_annotate_render_writes_complete_item(otj_path: Path, tmp_path: Path) -> None:
    wav = tmp_path / "audio" / "otj_synth.wav"
    opts = AnnotateOptions(render=wav, out_root=tmp_path / "ann", license="public-domain",
                           genre="classical", check_audio=True, check_dir=tmp_path / "audio")
    item, d = annotate(otj_path, opts)

    for name in ("annotation.json", "chords.lab", "beats.txt", "melody.json", "melody.mid"):
        assert (d / name).is_file(), name
    assert wav.is_file() and (tmp_path / "audio" / f"{item.id}.check.wav").is_file()
    assert item.tags.difficulty == "synthetic" and item.alignment.method == "score"
    assert item.audio is not None and len(item.audio.sha256) == 64

    # 100 BPM -> 0.6 s per beat; second chord (G) starts at beat 4 = 2.4 s
    lab = read_lab(d / "chords.lab")
    assert lab[0] == (0.0, 2.4, "C") and lab[1][:2] == (2.4, 4.8)
    times, positions = read_beats(d / "beats.txt")
    assert times[:3] == [0.0, 0.6, 1.2] and positions[:5] == [1, 2, 3, 4, 1]

    loaded, melody = load_item(d)
    assert loaded == item
    assert melody is not None and melody[0].pitch == 64 and melody[0].end == pytest.approx(0.6)


def test_copyrighted_items_keep_melody_local(otj_path: Path, tmp_path: Path) -> None:
    item, d = annotate(otj_path, AnnotateOptions(out_root=tmp_path, license="copyrighted"))
    assert item.melody_file == "melody.local.json"
    assert (d / "melody.local.json").exists() and (d / "melody.local.mid").exists()
    assert not (d / "melody.json").exists()
    (d / "melody.local.json").unlink()            # another machine: local file absent
    _, melody = load_item(d)
    assert melody is None


def test_annotate_fixed_tempo_alignment(otj_path: Path, tmp_path: Path) -> None:
    from chordscribe.annotations.alignment import render_score, score_tempo_map
    from chordscribe.pipeline.audio_io import save_wav

    # A "metronome recording" at 120 BPM with bar 1 starting at 1.5 s
    d = extract_score(otj_path)
    tm = score_tempo_map(d).model_copy(update={
        "anchors_s": [1.5 + q * 0.5 for q in score_tempo_map(d).anchors_ql]})
    wav = tmp_path / "metronome.wav"
    save_wav(wav, render_score(d, tm), 22050)
    item, _ = annotate(otj_path, AnnotateOptions(audio=wav, bpm=120, offset_s=1.5,
                                                 out_root=tmp_path / "ann"))
    assert item.alignment.method == "fixed"
    assert item.beats[:3] == [1.5, 2.0, 2.5]
    assert item.chords[1].start == pytest.approx(1.5 + 4 * 0.5)


def test_merge_monophonic_duet() -> None:
    from chordscribe.annotations.score_io import merge_monophonic

    male = [_n(0, 2, 55), _n(2, 2, 57)]
    female = [_n(1, 2, 67), _n(4, 2, 69), _n(6, 1, 71)]
    harmony_male = [_n(6, 1, 59)]                    # sung together: keep the top note
    got = merge_monophonic(male + female + harmony_male)
    assert [(n.onset_ql, n.duration_ql, n.pitch) for n in got] == [
        (0, 1, 55), (1, 1, 67), (2, 2, 57), (4, 2, 69), (6, 1, 71)]


def test_grand_staff_piano_is_default_harmony(tmp_path: Path) -> None:
    """music21 splits a two-staff piano into PartStaffs; harmony must use both hands."""
    from music21 import chord, instrument, layout

    sc = stream.Score()
    rh, lh = stream.PartStaff(), stream.PartStaff()
    for staff, content in ((rh, chord.Chord(["E4", "G4", "C5"], quarterLength=4)),
                           (lh, note.Note("C2", quarterLength=4))):
        staff.insert(0, instrument.Piano())
        m = stream.Measure(number=1)
        m.insert(0, meter.TimeSignature("4/4"))
        m.append(content)
        staff.append(m)
    mel = stream.Part()
    mel.partName = "Voice"
    m = stream.Measure(number=1)
    m.insert(0, meter.TimeSignature("4/4"))
    m.append(note.Note("G4", quarterLength=4))
    mel.append(m)
    for p in (mel, rh, lh):
        sc.insert(0, p)
    sc.insert(0, layout.StaffGroup([rh, lh], symbol="brace"))
    path = tmp_path / "grand.musicxml"
    sc.write("musicxml", fp=str(path))
    d = extract_score(path)
    assert {n.pitch for n in d.harmony} == {36, 64, 67, 72}     # both hands
    assert d.chords[0].label == "C"                              # root position: C2 in the bass
