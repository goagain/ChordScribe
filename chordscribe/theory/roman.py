"""Roman numerals and jianpu scale-degree digits relative to a key (ADR-037)."""

from __future__ import annotations

from typing import Literal

from chordscribe.theory.chords import Chord

Mode = Literal["major", "minor"]

MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
NATURAL_MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)
NUMERALS = ("I", "II", "III", "IV", "V", "VI", "VII")
_MINOR_QUALITIES = {"min", "min7", "min6", "minmaj7", "min9", "dim", "dim7", "hdim7"}
_SEVENTHS = {"7", "maj7", "min7", "minmaj7", "dim7", "hdim7", "9", "maj9", "min9"}
_SUFFIX = {
    "dim": "°", "dim7": "°7", "hdim7": "ø7", "aug": "+", "7": "7", "maj7": "maj7",
    "min7": "7", "minmaj7": "(maj7)", "9": "9", "maj9": "maj9", "min9": "9",
    "sus2": "sus2", "sus4": "sus4", "maj6": "add6", "min6": "add6",
}


def degree_of(interval: int, scale: tuple[int, ...]) -> tuple[str, int]:
    """Semitones above the tonic -> (accidental, 0-based scale degree)."""
    interval %= 12
    if interval == 6 and 6 not in scale:      # tritone: #4 (#iv°, jianpu 升4), not b5
        return "#", 3
    if interval in scale:
        return "", scale.index(interval)
    if (interval + 1) % 12 in scale:
        return "b", scale.index((interval + 1) % 12)
    return "#", scale.index((interval - 1) % 12)


def roman_numeral(chord: Chord, tonic_pc: int, mode: Mode) -> str:
    """e.g. G7 in C -> 'V7', G7/B -> 'V65', Bb in C -> 'bVII', Bdim in C -> 'vii°'."""
    if chord.root is None:
        return "N"
    scale = MAJOR_SCALE if mode == "major" else NATURAL_MINOR_SCALE
    acc, deg = degree_of(chord.root - tonic_pc, scale)
    numeral = NUMERALS[deg]
    if chord.quality in _MINOR_QUALITIES:
        numeral = numeral.lower()
    suffix = _SUFFIX.get(chord.quality, "")
    if chord.bass:
        figure = _inversion_figure(chord)
        if figure is None:                          # non-chord-tone bass
            return f"{acc}{numeral}{suffix}/{chord.bass}"
        if chord.quality in _SEVENTHS:
            suffix = suffix.removesuffix("7").removesuffix("9")
        suffix += figure
    return f"{acc}{numeral}{suffix}"


def _inversion_figure(chord: Chord) -> str | None:
    third = {3, 4}
    fifth = {6, 7, 8}
    seventh = {9, 10, 11}
    b = chord.bass
    is_seventh = chord.quality in _SEVENTHS
    if b in third:
        return "65" if is_seventh else "6"
    if b in fifth:
        return "43" if is_seventh else "64"
    if b in seventh and is_seventh:
        return "42"
    return None


def scale_digit(chord: Chord, tonic_pc: int, mode: Mode) -> str:
    """Jianpu degree of the root, numbered from the relative major for minor keys
    (C-pop convention: Am F C G in A minor reads 6 4 1 5)."""
    if chord.root is None:
        return "0"
    major_tonic = tonic_pc if mode == "major" else (tonic_pc + 3) % 12
    acc, deg = degree_of(chord.root - major_tonic, MAJOR_SCALE)
    return f"{acc}{deg + 1}"


def is_diatonic(chord: Chord, tonic_pc: int, mode: Mode) -> bool:
    """All chord tones in the key's scale (natural minor for minor keys)."""
    scale = MAJOR_SCALE if mode == "major" else NATURAL_MINOR_SCALE
    allowed = {(tonic_pc + s) % 12 for s in scale}
    return chord.root is not None and chord.pitch_classes <= allowed
