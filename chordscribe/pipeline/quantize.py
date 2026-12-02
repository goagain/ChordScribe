"""Stage 7 — map seconds onto the beat grid and snap to a rhythmic grid (ADR-011).

Score beat 0 is the first detected downbeat, moved back by whole bars if any note or chord
starts earlier (so there is never a partial pickup bar — leading rests instead).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from chordscribe.config import QuantizeConfig
from chordscribe.pipeline.base import Stage, StageContext
from chordscribe.pipeline.models import (
    BeatGrid,
    ChordSequence,
    Melody,
    QChord,
    QNote,
    QuantizedScore,
    QuantizeInput,
)


def seconds_to_beats(t: float | np.ndarray, beat_times: list[float]) -> np.ndarray:
    """Fractional beat index of time(s) t; linear extrapolation beyond the first/last beat."""
    beats = np.asarray(beat_times, dtype=float)
    t_arr = np.atleast_1d(np.asarray(t, dtype=float))
    idx = np.arange(len(beats), dtype=float)
    out = np.interp(t_arr, beats, idx)
    first_period = beats[1] - beats[0]
    last_period = beats[-1] - beats[-2]
    before = t_arr < beats[0]
    after = t_arr > beats[-1]
    out[before] = (t_arr[before] - beats[0]) / first_period
    out[after] = len(beats) - 1 + (t_arr[after] - beats[-1]) / last_period
    return out


def snap(x: float, subdivision: int) -> float:
    return round(x * subdivision) / subdivision


def quantize_notes(melody: Melody, beat_times: list[float], subdivision: int,
                   origin: float, fill_gaps_beats: float = 0.0) -> list[QNote]:
    """Snap note on/offsets to the grid, enforce monophony, fill small gaps, drop empty notes."""
    raw: list[QNote] = []
    for n in melody.notes:
        on, off = seconds_to_beats(np.array([n.start, n.end]), beat_times) - origin
        on_q = max(0.0, snap(float(on), subdivision))
        off_q = snap(float(off), subdivision)
        if off_q <= on_q:
            off_q = on_q + 1.0 / subdivision
        raw.append(QNote(onset_beats=on_q, duration_beats=off_q - on_q, pitch=n.pitch))
    raw.sort(key=lambda q: (q.onset_beats, -q.duration_beats))

    out: list[QNote] = []
    for q in raw:
        if out and q.onset_beats == out[-1].onset_beats:
            continue  # two notes snapped to the same onset: keep the first (longer) one
        if out and out[-1].onset_beats + out[-1].duration_beats > q.onset_beats:
            prev = out[-1]
            out[-1] = prev.model_copy(update={"duration_beats": q.onset_beats - prev.onset_beats})
        out.append(q)
    out = [q for q in out if q.duration_beats > 0]
    for i in range(len(out) - 1):
        cur, nxt = out[i], out[i + 1]
        gap = nxt.onset_beats - (cur.onset_beats + cur.duration_beats)
        if 0 < gap <= fill_gaps_beats + 1e-9:
            out[i] = cur.model_copy(update={"duration_beats": nxt.onset_beats - cur.onset_beats})
    return out


def quantize_chords(chords: ChordSequence, beat_times: list[float],
                    origin: float) -> list[QChord]:
    """Chords snap to whole beats; each lasts until the next; N segments become gaps."""
    starts: list[tuple[float, str]] = []
    for seg in chords.segments:
        on = snap(float(seconds_to_beats(seg.start, beat_times)[0] - origin), 1)
        if starts and starts[-1][0] == on:
            starts[-1] = (on, seg.label)   # later segment wins a collision
        elif starts and starts[-1][1] == seg.label:
            continue                       # same chord continues
        else:
            starts.append((on, seg.label))
    if not chords.segments:
        return []
    end_beat = snap(float(seconds_to_beats(chords.segments[-1].end, beat_times)[0] - origin), 1)
    out: list[QChord] = []
    for i, (on, label) in enumerate(starts):
        nxt = starts[i + 1][0] if i + 1 < len(starts) else end_beat
        if label != "N" and nxt > on:
            out.append(QChord(onset_beats=on, duration_beats=nxt - on, label=label))
    return out


def choose_origin(beats: BeatGrid, earliest_time: float) -> int:
    """Beat index used as score beat 0: first downbeat, moved back whole bars as needed."""
    meter = beats.time_signature.numerator
    first_down = next((i for i, p in enumerate(beats.beat_positions) if p == 1), 0)
    earliest = float(seconds_to_beats(earliest_time, beats.beats)[0])
    bars_back = max(0, math.ceil((first_down - earliest - 1e-6) / meter))
    return first_down - bars_back * meter


class QuantizeStage(Stage[QuantizeInput, QuantizedScore]):
    name = "quantize"
    version = "2"  # v2: gap filling
    output_model = QuantizedScore

    def __init__(self, config: QuantizeConfig) -> None:
        self.config = config

    def config_fingerprint(self) -> dict[str, Any]:
        return self.config.model_dump()

    def run(self, inp: QuantizeInput, ctx: StageContext) -> QuantizedScore:
        beats = inp.beats
        sub = self.config.subdivision
        starts = [n.start for n in inp.melody.notes]
        starts += [s.start for s in inp.chords.segments if s.label != "N"]
        origin = choose_origin(beats, min(starts) if starts else 0.0)

        notes = quantize_notes(inp.melody, beats.beats, sub, origin, self.config.fill_gaps_beats)
        chords = quantize_chords(inp.chords, beats.beats, origin)
        meter = beats.time_signature.numerator
        last = max([q.onset_beats + q.duration_beats for q in notes]
                   + [c.onset_beats + c.duration_beats for c in chords] + [float(meter)])
        total = math.ceil(last / meter) * meter
        return QuantizedScore(notes=notes, chords=chords, time_signature=beats.time_signature,
                              tempo_bpm=beats.tempo_bpm, subdivision=sub,
                              origin_beat_index=origin, total_beats=float(total))
