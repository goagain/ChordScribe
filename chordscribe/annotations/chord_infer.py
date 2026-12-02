"""Infer chord labels from symbolic piano notes (ADR-020). Pure functions, no music21."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from chordscribe.annotations.models import ScoreBeat, ScoreChord, ScoreNote
from chordscribe.theory import QUALITY_INTERVALS, Chord

VOCABULARY = ("maj", "min", "7", "maj7", "min7", "dim", "dim7", "hdim7", "aug", "sus2", "sus4")
BASS_ROOT_BONUS = 0.15      # cosine bonus when the bass note is the candidate's root
SIGNIFICANT = 0.15          # a pitch class counts if its weight >= 15% of the strongest
BASS_MIN_SHARE = 0.25       # the bass note must sound for >= 25% of the window
BASS_CARRY = 7              # a window's lowest note replaces the running bass only if it is
                            # less than a fifth above it; otherwise the old bass carries on


def _templates() -> list[tuple[Chord, np.ndarray]]:
    out = []
    for quality in VOCABULARY:
        for root in range(12):
            t = np.zeros(12)
            for iv in QUALITY_INTERVALS[quality]:
                t[(root + iv) % 12] = 1.0
            out.append((Chord.from_parts(root, quality), t / np.linalg.norm(t)))
    return out


_TEMPLATES = _templates()


def strong_positions(numerator: int) -> set[int]:
    """Beat positions where harmony usually changes: the downbeat, plus mid-bar in even meters."""
    return {1, numerator // 2 + 1} if numerator % 2 == 0 and numerator >= 4 else {1}


def windows(beats: Sequence[ScoreBeat], end_ql: float, numerator: int,
            mode: Literal["beat", "half_bar"] = "beat") -> list[tuple[float, float, int]]:
    """Analysis windows (start_ql, end_ql, beat position): every beat, or every half bar
    (whole bar for odd meters)."""
    if mode == "beat":
        starts = [(b.onset_ql, b.position) for b in beats]
    else:
        strong = strong_positions(numerator)
        starts = [(b.onset_ql, b.position) for b in beats if b.position in strong]
        if beats and (not starts or starts[0][0] > beats[0].onset_ql):
            starts.insert(0, (beats[0].onset_ql, beats[0].position))  # pickup window
    bounds = [*starts, (end_ql, 0)]
    return [(a, b, pos) for (a, pos), (b, _) in zip(bounds[:-1], bounds[1:], strict=True)
            if b > a]


def window_profile(notes: Sequence[ScoreNote], start: float, end: float
                   ) -> tuple[np.ndarray, int | None]:
    """Duration-weighted pitch-class histogram and the lowest (MIDI) pitch of one window."""
    weights = np.zeros(12)
    length = end - start
    bass: int | None = None
    lowest_any: int | None = None
    for n in notes:
        overlap = min(end, n.onset_ql + n.duration_ql) - max(start, n.onset_ql)
        if overlap <= 1e-9:
            continue
        weights[n.pitch % 12] += overlap
        if lowest_any is None or n.pitch < lowest_any:
            lowest_any = n.pitch
        if overlap >= BASS_MIN_SHARE * length and (bass is None or n.pitch < bass):
            bass = n.pitch
    return weights, (bass if bass is not None else lowest_any)


def running_bass(lowest: Sequence[int | None]) -> list[int | None]:
    """Bass pitch class per window, carrying a struck bass note across windows that only
    contain upper-register notes (e.g. the chord on beat 2 after the bass on beat 1)."""
    out: list[int | None] = []
    current: int | None = None
    for low in lowest:
        if low is None:
            current = None                     # a rest clears the bass
        elif current is None or low < current + BASS_CARRY:
            current = low
        out.append(current % 12 if current is not None else None)
    return out


def best_chord(weights: np.ndarray, bass_pc: int | None) -> tuple[Chord, float]:
    """Highest-scoring vocabulary chord (+ inversion from the bass) and a [0,1] confidence."""
    v = weights / (np.linalg.norm(weights) + 1e-12)
    scored = []
    for chord, t in _TEMPLATES:
        s = float(v @ t)
        if bass_pc is not None and chord.root == bass_pc:
            s += BASS_ROOT_BONUS
        scored.append((s, chord))
    scored.sort(key=lambda x: -x[0])
    (best_s, best), (second_s, _) = scored[0], scored[1]
    assert best.root is not None
    if bass_pc is not None and bass_pc != best.root and bass_pc in best.pitch_classes:
        best = Chord.from_parts(best.root, best.quality, bass=bass_pc - best.root)
    confidence = round(float(np.clip((best_s - second_s) / 0.2, 0.0, 1.0)), 4)
    return best, confidence


def _significant(weights: np.ndarray) -> set[int]:
    if weights.sum() <= 0:
        return set()
    return {pc for pc in range(12) if weights[pc] >= SIGNIFICANT * weights.max()}


def _pool_arpeggios(wins: list[tuple[float, float, int]],
                    profiles: list[tuple[np.ndarray, int | None]], sig: list[set[int]],
                    full: list[bool], candidate: list[tuple[Chord, float] | None]) -> None:
    """In place: a run of 2+ thin windows starting on a downbeat (and ending at the next
    full window or downbeat) whose pooled notes form 3+ pitch classes becomes one chord.
    Runs starting mid-bar are left alone — after an established chord they are walking
    lines / passing tones, not arpeggios."""
    i, n = 0, len(wins)
    while i < n:
        if full[i] or not sig[i] or wins[i][2] != 1:
            i += 1
            continue
        j = i + 1
        while j < n and not full[j] and sig[j] and wins[j][2] != 1:
            j += 1
        if j - i >= 2:
            pooled = sum((profiles[k][0] for k in range(i, j)), np.zeros(12))
            pooled_sig = _significant(pooled)
            if len(pooled_sig) >= 3:
                chord = best_chord(pooled, profiles[i][1])
                for k in range(i, j):
                    full[k], candidate[k], sig[k] = True, chord, pooled_sig
        i = j


def infer_chords(notes: Sequence[ScoreNote], beats: Sequence[ScoreBeat], end_ql: float,
                 numerator: int, mode: Literal["beat", "half_bar"] = "beat"
                 ) -> list[ScoreChord]:
    """Label every window, then merge equal neighbours.

    Pass 1 labels *full* windows (3+ significant pitch classes) by template matching, and
    pools **arpeggios**: a run of thin windows that starts on a downbeat is labelled from
    the union of its notes (C-E-G-C over four beats is a C chord no single beat shows).
    Pass 2 walks left to right:
    * empty window -> N
    * full window whose pitch classes fit the previous chord -> hold the previous chord
    * thin window (<= 2 pitch classes) on a strong beat that fits the *immediately
      following* full chord -> that chord ("boom-chick": the bass on beat 1 announces the
      change the chord on beat 2 confirms)
    * any other thin window -> hold the previous chord, whether it fits (chord tone) or not
      (passing / approach tone: a single note can't establish a chord). Only with no
      previous chord: the next chord if it fits, else template matching.
    """
    wins = windows(beats, end_ql, numerator, mode)
    strong = strong_positions(numerator)
    raw = [window_profile(notes, a, b) for a, b, _ in wins]
    basses = running_bass([low for _, low in raw])
    profiles = [(w, bass) for (w, _), bass in zip(raw, basses, strict=True)]
    sig = [_significant(w) for w, _ in profiles]
    full = [len(s) >= 3 for s in sig]
    candidate = [best_chord(w, bass) if f else None
                 for (w, bass), f in zip(profiles, full, strict=True)]
    _pool_arpeggios(wins, profiles, sig, full, candidate)

    labelled: list[tuple[float, float, Chord, float]] = []
    prev: tuple[Chord, float] | None = None
    for i, (start, end, pos) in enumerate(wins):
        pcs = sig[i]
        nxt = candidate[i + 1] if i + 1 < len(wins) else None
        has_prev = prev is not None and not prev[0].is_no_chord
        if not pcs:
            choice: tuple[Chord, float] | None = (Chord.no_chord(), 1.0)
        elif full[i]:
            fits_prev = has_prev and pcs <= prev[0].pitch_classes  # type: ignore[index]
            choice = prev if fits_prev else candidate[i]
        elif pos in strong and nxt is not None and pcs <= nxt[0].pitch_classes:
            choice = nxt
        elif has_prev:
            choice = prev                     # chord tone or passing tone: hold
        elif nxt is not None and pcs <= nxt[0].pitch_classes:
            choice = nxt
        else:
            choice = best_chord(*profiles[i])
        assert choice is not None
        labelled.append((start, end, choice[0], choice[1]))
        prev = choice

    out: list[ScoreChord] = []
    for start, end, chord, conf in labelled:
        label = chord.to_harte()
        if out and out[-1].label == label:
            last = out[-1]
            out[-1] = last.model_copy(update={"duration_ql": end - last.onset_ql,
                                              "confidence": min(last.confidence, conf)})
        else:
            out.append(ScoreChord(onset_ql=start, duration_ql=end - start, label=label,
                                  source="inferred", confidence=round(conf, 4)))
    return out
