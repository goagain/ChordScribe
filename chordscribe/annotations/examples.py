"""Royalty-free example scores built in code (Beethoven's Ode to Joy, public domain;
arrangement original to this project). Used by tests and the committed example item.

The example deliberately exercises the annotation edge cases:
* alto sax melody notated at *written* pitch (Eb instrument, a major sixth above sounding)
* repeat with first/second endings (voltas)
* piano part with no chord symbols: "boom-chick" comping (bass on 1 and 3, chords on 2 and 4)
  plus one arpeggiated bar — the cases ADR-020's rules are built for
* optional chord symbols written in the sax part (to test that they transpose too)
"""

from __future__ import annotations

from music21 import (
    bar,
    chord,
    harmony,
    instrument,
    interval,
    key,
    meter,
    note,
    spanner,
    stream,
    tempo,
)

# Concert-pitch melody per bar (pitch or None=rest, quarter lengths).
_MELODY: list[list[tuple[str | None, float]]] = [
    [("E4", 1), ("E4", 1), ("F4", 1), ("G4", 1)],        # 1  (repeat start)
    [("G4", 1), ("F4", 1), ("E4", 1), ("D4", 1)],        # 2
    [("C4", 1), ("C4", 1), ("D4", 1), ("E4", 1)],        # 3
    [("E4", 1.5), ("D4", 0.5), ("D4", 2)],               # 4  volta 1
    [("D4", 1.5), ("C4", 0.5), ("C4", 2)],               # 5  volta 2
]
# Concert chords per bar: list of (label figure, quarter lengths) — the ground truth.
CHORDS: list[list[tuple[str, float]]] = [
    [("C", 4)], [("G", 4)], [("C", 4)], [("G", 4)], [("G", 2), ("C", 2)],
]
EXPANDED_MEASURES = [1, 2, 3, 4, 1, 2, 3, 5]
BPM = 100

_ROOT_BASS = {"C": "C3", "G": "G2"}
_UPPER = {"C": ["E4", "G4", "C5"], "G": ["D4", "G4", "B4"]}


def _piano_bar(index: int) -> list[note.GeneralNote]:
    """Boom-chick comping; bar 3 is an arpeggio instead."""
    if index == 2:
        return [note.Note(p, quarterLength=1) for p in ("C3", "E3", "G3", "C4")]
    out: list[note.GeneralNote] = []
    for figure, ql in CHORDS[index]:
        for _ in range(int(ql // 2)):
            out.append(note.Note(_ROOT_BASS[figure], quarterLength=1))
            out.append(chord.Chord(_UPPER[figure], quarterLength=1))
    return out


def _add_repeats(part: stream.Part) -> None:
    ms = list(part.getElementsByClass(stream.Measure))
    ms[0].leftBarline = bar.Repeat(direction="start")
    ms[3].rightBarline = bar.Repeat(direction="end")
    part.insert(0, spanner.RepeatBracket(ms[3], number=1))
    part.insert(0, spanner.RepeatBracket(ms[4], number=2))


def ode_to_joy(with_chord_symbols: bool = False) -> stream.Score:
    to_written = interval.Interval("M6")   # alto sax: written = sounding + M6
    sax = stream.Part()
    sax.partName = "Alto Saxophone"
    sax.insert(0, instrument.AltoSaxophone())
    sax.atSoundingPitch = False
    piano = stream.Part()
    piano.partName = "Piano"
    piano.insert(0, instrument.Piano())

    for i, bar_notes in enumerate(_MELODY):
        ms, mp = stream.Measure(number=i + 1), stream.Measure(number=i + 1)
        if i == 0:
            for m, k in ((ms, "A"), (mp, "C")):          # sax key sig is written (A major)
                m.insert(0, meter.TimeSignature("4/4"))
                m.insert(0, key.Key(k))
            ms.insert(0, tempo.MetronomeMark(number=BPM))
            mp.insert(0, tempo.MetronomeMark(number=BPM))
        offset = 0.0
        for p, ql in bar_notes:
            if p is None:
                ms.insert(offset, note.Rest(quarterLength=ql))
            else:
                ms.insert(offset, note.Note(p, quarterLength=ql).transpose(to_written))
            offset += ql
        if with_chord_symbols:
            off = 0.0
            for figure, ql in CHORDS[i]:
                cs = harmony.ChordSymbol(figure)
                cs.transpose(to_written, inPlace=True)   # written in the sax's key
                ms.insert(off, cs)
                off += ql
        for el in _piano_bar(i):
            mp.append(el)
        sax.append(ms)
        piano.append(mp)

    _add_repeats(sax)
    _add_repeats(piano)
    score = stream.Score()
    score.insert(0, sax)
    score.insert(0, piano)
    return score


def expected_concert_chords() -> list[tuple[float, float, str]]:
    """Ground-truth chords in quarter lengths over the expanded form (merged)."""
    out: list[tuple[float, float, str]] = []
    t = 0.0
    for m in EXPANDED_MEASURES:
        for figure, ql in CHORDS[m - 1]:
            label = {"C": "C", "G": "G"}[figure]
            if out and out[-1][2] == label:
                out[-1] = (out[-1][0], t + ql, label)
            else:
                out.append((t, t + ql, label))
            t += ql
    return out


def expected_concert_melody() -> list[tuple[float, float, int]]:
    """(onset_ql, duration_ql, midi) over the expanded form, sounding pitch."""
    out = []
    t = 0.0
    for m in EXPANDED_MEASURES:
        for p, ql in _MELODY[m - 1]:
            if p is not None:
                out.append((t, ql, note.Note(p).pitch.midi))
            t += ql
    return out
