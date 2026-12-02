"""Pitch classes, note spelling and MIDI helpers. Dependency-free."""

from __future__ import annotations

import math
from typing import Literal

Mode = Literal["major", "minor"]

SHARP_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLAT_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
# Neutral spelling used when no key context is known (common lead-sheet practice).
DEFAULT_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")

_LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Major-key tonics (pitch classes) whose key signatures use flats: F Bb Eb Ab Db.
_FLAT_MAJOR_TONICS = {5, 10, 3, 8, 1}

# Conventional tonic names per mode (e.g. Db major but C# minor).
_MAJOR_TONIC_NAMES = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_MINOR_TONIC_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B")


def name_to_pc(name: str) -> int:
    """'C' -> 0, 'C#' -> 1, 'Db' -> 1, 'B#' -> 0, 'Cb' -> 11, 'E-' (music21 flat) -> 3."""
    if not name:
        raise ValueError("empty note name")
    letter = name[0].upper()
    if letter not in _LETTER_PC:
        raise ValueError(f"invalid note name: {name!r}")
    pc = _LETTER_PC[letter]
    for ch in name[1:]:
        if ch == "#":
            pc += 1
        elif ch in ("b", "-"):
            pc -= 1
        else:
            raise ValueError(f"invalid accidental in note name: {name!r}")
    return pc % 12


def pc_to_name(pc: int, prefer_flats: bool | None = None) -> str:
    """Spell a pitch class. None = neutral lead-sheet spelling (C# Eb F# Ab Bb)."""
    pc %= 12
    if prefer_flats is None:
        return DEFAULT_NAMES[pc]
    return FLAT_NAMES[pc] if prefer_flats else SHARP_NAMES[pc]


def key_prefers_flats(tonic_pc: int, mode: Mode) -> bool:
    """Whether a key's signature uses flats (minor keys follow their relative major)."""
    major_pc = tonic_pc % 12 if mode == "major" else (tonic_pc + 3) % 12
    return major_pc in _FLAT_MAJOR_TONICS


def key_tonic_name(tonic_pc: int, mode: Mode) -> str:
    names = _MAJOR_TONIC_NAMES if mode == "major" else _MINOR_TONIC_NAMES
    return names[tonic_pc % 12]


def hz_to_midi(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def midi_to_hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def midi_to_name(midi: int, prefer_flats: bool | None = None) -> str:
    """60 -> 'C4'. Octave numbering follows scientific pitch notation."""
    return f"{pc_to_name(midi % 12, prefer_flats)}{midi // 12 - 1}"
