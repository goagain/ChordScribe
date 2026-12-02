"""Contracts for ground-truth annotations (ADR-017).

Two layers:
* symbolic, in quarter-length offsets from the (repeat-expanded) score start: ``ScoreNote``,
  ``ScoreChord``, ``ScoreBeat``, collected in ``ScoreData``;
* timed, in seconds within one recording: ``AnnotationItem`` (written to annotation.json).

``TempoMap`` is the only bridge between the two (ADR-021).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

import numpy as np
from pydantic import Field

from chordscribe.pipeline.models import Contract, Note, TimeSignature

ChordSource = Literal["explicit", "inferred"]
Difficulty = Literal["synthetic", "solo", "full_mix"]
License = Literal["public-domain", "original", "copyrighted"]
AlignMethod = Literal["score", "fixed", "beats", "dtw"]
# gold: an authoritative source (official score, or chords verified by ear) aligned exactly
# or verified with the check audio. silver: plausible but unverified (unofficial/fan
# transcription, unreviewed inferred chords). Phase 3 reports the two separately.
LabelQuality = Literal["gold", "silver"]

SCHEMA_VERSION = 1


# --------------------------------------------------------------------------- symbolic
class ScoreNote(Contract):
    onset_ql: float
    duration_ql: float
    pitch: int = Field(ge=0, le=127)    # sounding pitch
    part: str


class ScoreBeat(Contract):
    onset_ql: float
    position: int                       # 1 = downbeat
    measure: int                        # measure number as printed (repeats -> repeated numbers)


class ScoreChord(Contract):
    onset_ql: float
    duration_ql: float
    label: str                          # Harte
    source: ChordSource
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class ScoreData(Contract):
    """Everything extracted from a score, before any timing is applied."""

    title: str
    melody_part: str
    harmony_part: str | None
    melody: list[ScoreNote]
    harmony: list[ScoreNote]
    beats: list[ScoreBeat]
    chords: list[ScoreChord]
    key_tonic: str
    key_mode: Literal["major", "minor"]
    key_source: Literal["score", "analyzed"]
    time_signature: TimeSignature
    tempo_marks: list[tuple[float, float]]   # (offset_ql, quarter-note BPM), sorted
    end_ql: float
    measure_sequence: list[int]               # printed measure numbers after expansion


# --------------------------------------------------------------------------- timing
class TempoMap(Contract):
    """Piecewise-linear map from score offset (quarter lengths) to seconds."""

    anchors_ql: list[float]
    anchors_s: list[float]

    def to_seconds(self, ql: float | list[float] | np.ndarray) -> np.ndarray:
        x = np.asarray(self.anchors_ql, dtype=float)
        y = np.asarray(self.anchors_s, dtype=float)
        q = np.atleast_1d(np.asarray(ql, dtype=float))
        if len(x) == 1:
            return y[0] + (q - x[0]) * 0.5     # degenerate map: assume 120 qpm
        out = np.interp(q, x, y)
        lo, hi = q < x[0], q > x[-1]
        out[lo] = y[0] + (q[lo] - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
        out[hi] = y[-1] + (q[hi] - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2])
        return out


class AlignmentInfo(Contract):
    method: AlignMethod
    params: dict[str, Any] = {}
    quality: float | None = None        # method-specific, higher is better, in [0, 1]
    notes: str = ""


# --------------------------------------------------------------------------- item
class FileInfo(Contract):
    filename: str
    sha256: str


class AudioInfo(FileInfo):
    duration_s: float
    audio_stream: int | None = None     # which audio track of a multi-track file (ADR-017)


class AudioRecipe(Contract):
    """How to regenerate an item's audio anywhere (CI has no copyrighted audio) — ADR-025.
    Regenerated audio may differ bit-for-bit across platforms (libm), so it is matched by
    recipe, not by sha256; the labels stay exactly aligned by construction."""

    kind: Literal["synth_suite", "render_score"]
    name: str | None = None              # synth_suite: song name in evals.synthetic_suite
    score: str | None = None             # render_score: repo-relative score path
    renderer: Literal["additive", "musescore"] = "additive"
    melody_part: str | None = None
    harmony_part: str | None = None
    sample_rate: int = 22050


class ItemTags(Contract):
    difficulty: Difficulty
    license: License
    label_quality: LabelQuality = "gold"
    genre: str | None = None
    extra: list[str] = []


class TimedChord(Contract):
    start: float
    end: float
    label: str
    source: ChordSource
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class AnnotationItem(Contract):
    schema_version: int = SCHEMA_VERSION
    id: str
    title: str
    created_at: datetime
    source_score: FileInfo
    audio: AudioInfo | None              # None: labels in score time at notated tempo
    tags: ItemTags
    key_tonic: str
    key_mode: Literal["major", "minor"]
    key_source: Literal["score", "analyzed"]
    time_signature: TimeSignature
    tempo_bpm: float                     # initial notated tempo (quarter notes)
    alignment: AlignmentInfo
    tempo_map: TempoMap
    beats: list[float]
    beat_positions: list[int]
    chords: list[TimedChord]
    chord_provenance: Literal["explicit", "inferred", "mixed", "none"]
    melody_part: str
    harmony_part: str | None
    melody_file: str                     # "melody.json" or "melody.local.json" (ADR-023)
    audio_recipe: AudioRecipe | None = None

    @property
    def key_label(self) -> str:
        return f"{self.key_tonic} {self.key_mode}"


class MelodyFile(Contract):
    """Content of melody.json / melody.local.json."""

    item_id: str
    notes: list[Note]
