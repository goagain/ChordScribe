"""Music-theory primitives shared by pipeline, annotations, evals and agent (ADR-003)."""

from chordscribe.theory.chords import (
    QUALITY_INTERVALS,
    Chord,
    chord_from_pitch_classes,
    normalize_label,
)
from chordscribe.theory.pitch import (
    hz_to_midi,
    key_prefers_flats,
    key_tonic_name,
    midi_to_hz,
    midi_to_name,
    name_to_pc,
    pc_to_name,
)

__all__ = [
    "QUALITY_INTERVALS",
    "Chord",
    "chord_from_pitch_classes",
    "hz_to_midi",
    "key_prefers_flats",
    "key_tonic_name",
    "midi_to_hz",
    "midi_to_name",
    "name_to_pc",
    "normalize_label",
    "pc_to_name",
]
