from pathlib import Path

import mido
import numpy as np
import pytest
from music21 import converter, harmony, note

from chordscribe.config import QuantizeConfig, ScoreConfig
from chordscribe.pipeline.base import Storage
from chordscribe.pipeline.models import (
    BeatGrid,
    ChordSegment,
    ChordSequence,
    KeyEstimate,
    Melody,
    Note,
    QuantizeInput,
    ScoreInput,
    TimeSignature,
)
from chordscribe.pipeline.quantize import QuantizeStage, seconds_to_beats, snap
from chordscribe.pipeline.score import ScoreStage, build_score, write_midi
from tests.conftest import run_stage

SPB = 0.5  # 120 BPM


def _grid(n_beats: int = 16, first_downbeat: int = 0, offset: float = 1.0) -> BeatGrid:
    beats = [offset + i * SPB for i in range(n_beats)]
    pos = [((i - first_downbeat) % 4) + 1 for i in range(n_beats)]
    return BeatGrid(beats=beats, beat_positions=pos, tempo_bpm=120.0,
                    time_signature=TimeSignature(), confidence=1.0, backend="test")


def _key(tonic: str = "C", pc: int = 0, mode: str = "major") -> KeyEstimate:
    return KeyEstimate(tonic=tonic, tonic_pc=pc, mode=mode, confidence=1.0,  # type: ignore[arg-type]
                       scores={})


def test_seconds_to_beats_interp_and_extrapolation() -> None:
    beats = [1.0, 1.5, 2.0, 2.5]
    out = seconds_to_beats(np.array([1.0, 1.25, 2.5, 3.0, 0.5]), beats)
    assert out == pytest.approx([0.0, 0.5, 3.0, 4.0, -1.0])


def test_snap() -> None:
    assert snap(1.13, 4) == 1.25
    assert snap(0.12, 4) == 0.0


def test_quantize_notes_chords_and_origin(storage: Storage) -> None:
    grid = _grid(first_downbeat=1)          # beat index 1 is the first downbeat
    melody = Melody(backend="test", notes=[
        Note(start=1.02, end=1.49, pitch=67),   # pickup on beat index 0 -> before downbeat
        Note(start=1.51, end=2.40, pitch=72),   # overlaps the next note -> truncated
        Note(start=2.24, end=2.51, pitch=71),
    ])
    chords = ChordSequence(backend="test", vocabulary="majmin", segments=[
        ChordSegment(start=0.0, end=1.5, label="N", confidence=1),
        ChordSegment(start=1.5, end=3.5, label="C", confidence=1),
        ChordSegment(start=3.5, end=4.5, label="G", confidence=1),
    ])
    q = run_stage(QuantizeStage(QuantizeConfig()),
                  QuantizeInput(melody=melody, chords=chords, beats=grid), storage)
    # pickup forces origin one bar back: first downbeat (1) - 4 = -3
    assert q.origin_beat_index == -3
    onsets = [n.onset_beats for n in q.notes]
    assert onsets == [3.0, 4.0, 5.5]
    assert q.notes[1].duration_beats == pytest.approx(1.5)     # truncated at next onset
    assert [(c.onset_beats, c.label) for c in q.chords] == [(4.0, "C"), (8.0, "G")]
    assert q.total_beats % 4 == 0


def _melody_and_q(storage: Storage) -> tuple[Melody, object]:
    grid = _grid()
    melody = Melody(backend="test", notes=[
        Note(start=1.0, end=1.5, pitch=70), Note(start=1.5, end=2.5, pitch=74),
        Note(start=2.5, end=3.0, pitch=77), Note(start=3.0, end=5.0, pitch=75)])
    chords = ChordSequence(backend="test", vocabulary="majmin", segments=[
        ChordSegment(start=1.0, end=3.0, label="Bb", confidence=1),
        ChordSegment(start=3.0, end=5.0, label="Eb:maj/3", confidence=1)])
    q = run_stage(QuantizeStage(QuantizeConfig()),
                  QuantizeInput(melody=melody, chords=chords, beats=grid), storage)
    return melody, q


def test_build_score_roundtrip(storage: Storage, tmp_path: Path) -> None:
    _, q = _melody_and_q(storage)
    score = build_score(q, _key("Bb", 10), "t")  # type: ignore[arg-type]
    xml = tmp_path / "s.musicxml"
    score.write("musicxml", fp=str(xml))
    parsed = converter.parse(str(xml))
    notes = [n for n in parsed.recurse().notes if isinstance(n, note.Note)]
    assert [n.pitch.midi for n in notes] == [70, 74, 77, 75]
    assert notes[0].pitch.name == "B-"                # flat key -> flat spelling
    figures = [c.figure for c in parsed.recurse().getElementsByClass(harmony.ChordSymbol)]
    assert figures[0] in ("B-", "Bb")
    assert figures[1].replace("-", "b") == "Eb/G"
    ks = next(parsed.recurse().getElementsByClass("KeySignature"))
    assert ks.sharps == -2


def test_score_stage_transposes_for_alto_sax(storage: Storage) -> None:
    melody, q = _melody_and_q(storage)
    art = run_stage(ScoreStage(ScoreConfig(instrument="alto_sax", pdf=False)),
                    ScoreInput(quantized=q, key=_key("Bb", 10), melody=melody),  # type: ignore[arg-type]
                    storage)
    assert art.pdf_path is None
    written = converter.parse(str(storage.resolve(art.transposed_musicxml_path)))
    notes = [n for n in written.recurse().notes if isinstance(n, note.Note)]
    # Eb alto sax: written = sounding + major sixth (9 semitones). Bb major -> G major.
    assert [n.pitch.midi for n in notes] == [79, 83, 86, 84]
    ks = next(written.recurse().getElementsByClass("KeySignature"))
    assert ks.sharps == 1
    fig = next(written.recurse().getElementsByClass(harmony.ChordSymbol)).figure
    assert fig.startswith("G")


def test_midi_is_audio_aligned(tmp_path: Path) -> None:
    melody = Melody(backend="test", notes=[Note(start=0.25, end=0.75, pitch=60),
                                           Note(start=0.75, end=1.5, pitch=62)])
    path = tmp_path / "m.mid"
    write_midi(melody, path)
    mid = mido.MidiFile(str(path))
    t = 0.0
    ons: list[tuple[float, int]] = []
    for msg in mid:       # iterating a MidiFile yields delta times in seconds
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            ons.append((round(t, 3), msg.note))
    assert ons == [(0.25, 60), (0.75, 62)]


def test_small_gaps_are_filled_large_gaps_kept(storage: Storage) -> None:
    grid = _grid()
    melody = Melody(backend="test", notes=[
        Note(start=1.0, end=1.35, pitch=60),    # ends 0.25 beat early -> filled
        Note(start=1.5, end=1.9, pitch=62),     # followed by a 1.25-beat gap -> kept
        Note(start=2.5, end=3.0, pitch=64)])
    chords = ChordSequence(backend="test", vocabulary="majmin", segments=[])
    q = run_stage(QuantizeStage(QuantizeConfig(fill_gaps_beats=0.5)),
                  QuantizeInput(melody=melody, chords=chords, beats=grid), storage)
    assert [(n.onset_beats, n.duration_beats) for n in q.notes] == [(0, 1.0), (1.0, 0.75),
                                                                     (3.0, 1.0)]


def test_melody_uses_treble_clef(storage: Storage) -> None:
    from music21 import clef

    _, q = _melody_and_q(storage)
    score = build_score(q, _key(), "t")  # type: ignore[arg-type]
    clefs = list(score.recurse().getElementsByClass(clef.Clef))
    assert isinstance(clefs[0], clef.TrebleClef)


def test_padded_score_keeps_melody_in_a_single_voice(tmp_path: Path) -> None:
    """Regression (real MV): padding to a full bar must not create a second voice — that
    made the melody invisible in MuseScore."""
    from chordscribe.pipeline.models import QChord, QNote, QuantizedScore

    q = QuantizedScore(
        notes=[QNote(onset_beats=1.0, duration_beats=0.5, pitch=68),
               QNote(onset_beats=1.5, duration_beats=1.0, pitch=72)],
        chords=[QChord(onset_beats=0.0, duration_beats=2.0, label="F:min"),
                QChord(onset_beats=2.0, duration_beats=2.0, label="C:maj9")],   # maj9 fallback
        time_signature=TimeSignature(), tempo_bpm=65.0, subdivision=4, origin_beat_index=0,
        total_beats=8.0)                                  # two bars; content ends at beat 2.5
    xml = tmp_path / "s.musicxml"
    build_score(q, _key("Ab", 8), "t").write("musicxml", fp=str(xml))  # type: ignore[arg-type]
    text = xml.read_text(encoding="utf-8")
    assert "<voice>0</voice>" not in text and "<backup>" not in text
    parsed = converter.parse(str(xml))
    assert not list(parsed.recurse().getElementsByClass("Voice"))
    assert [n.pitch.midi for n in parsed.recurse().notes if isinstance(n, note.Note)] == [68, 72]
    assert len(parsed.parts[0].getElementsByClass("Measure")) == 2
    assert len(list(parsed.recurse().getElementsByClass(harmony.ChordSymbol))) == 2


@pytest.mark.parametrize("notes,chords,total", [
    ([(0, 4, 60)], [(0, 2, "C"), (2, 2, "G")], 4),                    # chord inside a note
    ([(3, 2, 60)], [(0, 4, "C"), (4, 4, "G")], 8),                    # ...across a barline
    ([(0, 3, 60)], [(0, 2, "C"), (2, 2, "G")], 8),                    # ...plus tail padding
])
def test_chords_inside_sustained_notes_never_create_voices(
        tmp_path: Path, notes: list, chords: list, total: float) -> None:
    from chordscribe.pipeline.models import QChord, QNote, QuantizedScore

    q = QuantizedScore(
        notes=[QNote(onset_beats=a, duration_beats=d, pitch=p) for a, d, p in notes],
        chords=[QChord(onset_beats=a, duration_beats=d, label=lab) for a, d, lab in chords],
        time_signature=TimeSignature(), tempo_bpm=60.0, subdivision=4, origin_beat_index=0,
        total_beats=total)
    xml = tmp_path / "s.musicxml"
    build_score(q, _key(), "t").write("musicxml", fp=str(xml))  # type: ignore[arg-type]
    text = xml.read_text(encoding="utf-8")
    assert "<backup>" not in text and "<voice>0</voice>" not in text
    parsed = converter.parse(str(xml))
    got = [(float(c.getOffsetInHierarchy(parsed.parts[0])), c.figure)
           for c in parsed.recurse().getElementsByClass(harmony.ChordSymbol)]
    assert got == [(float(a), lab) for a, _, lab in chords]
