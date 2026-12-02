"""Tiny additive synthesizer for synthetic test material with exact ground truth.

Used by tests and by ``chordscribe demo-audio``. Nothing here is meant to sound good — it
is meant to be perfectly labelled, royalty-free and reproducible (seeded noise).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from chordscribe.theory import Chord, midi_to_hz


@dataclass
class SynthSong:
    chords: list[tuple[str, float]]              # (Harte label, duration in beats)
    melody: list[tuple[int | None, float]]       # (MIDI pitch or None for rest, beats)
    bpm: float = 100.0
    meter: int = 4
    drums: bool = True
    lead_in_beats: float = 0.0                   # silence before the music starts
    key: str = "C major"                         # ground-truth key ("<tonic> <mode>")


@dataclass
class GroundTruth:
    chords: list[tuple[float, float, str]] = field(default_factory=list)   # (start, end, label)
    notes: list[tuple[float, float, int]] = field(default_factory=list)    # (start, end, midi)
    beats: list[float] = field(default_factory=list)
    downbeats: list[float] = field(default_factory=list)
    beat_positions: list[int] = field(default_factory=list)
    tempo_bpm: float = 0.0
    key: str = ""


# I–V–vi–IV in C, twice, with a chord-tone melody. ~19 s at 100 BPM.
DEMO_SONG = SynthSong(
    chords=[("C", 4), ("G", 4), ("A:min", 4), ("F", 4)] * 2,
    melody=[(64, 1), (67, 1), (72, 2), (71, 1), (67, 1), (62, 2),
            (72, 1.5), (69, 0.5), (64, 2), (65, 1), (69, 1), (72, 1), (None, 1)] * 2,
    bpm=100.0,
)


def _envelope(n: int, sr: int, attack: float, decay: float) -> np.ndarray:
    t = np.arange(n) / sr
    env = np.minimum(1.0, t / max(attack, 1e-4)) * np.exp(-t / decay)
    release = min(n, int(0.02 * sr))
    if release:
        env[-release:] *= np.linspace(1.0, 0.0, release)
    return env


def _tone(midi: float, n: int, sr: int, harmonics: int, decay: float,
          attack: float = 0.005) -> np.ndarray:
    t = np.arange(n) / sr
    f = midi_to_hz(midi)
    y = np.zeros(n)
    for k in range(1, harmonics + 1):
        if f * k < sr / 2:
            y += np.sin(2 * np.pi * f * k * t) / k
    return y * _envelope(n, sr, attack, decay)


def _voicing(chord: Chord) -> tuple[int, list[int]]:
    """Bass note in octave 2 and a close-position voicing around C4."""
    assert chord.root is not None
    bass = 36 + chord.bass_pc
    upper = sorted(48 + ((chord.root + iv) % 12) + (12 if (chord.root + iv) % 12 < 5 else 0)
                   for iv in chord.intervals)
    return bass, upper


# Timbres for rendering arbitrary note lists: (harmonics, decay seconds, attack seconds, gain)
TIMBRES: dict[str, tuple[int, float, float, float]] = {
    "piano": (4, 0.7, 0.005, 0.12),   # struck, decaying
    "lead": (6, 2.0, 0.02, 0.25),     # sustained, sax/voice-like
}


def render_events(events: list[tuple[float, float, int, str]], sr: int = 22050,
                  tail_s: float = 1.0) -> np.ndarray:
    """Render (start_s, end_s, midi, timbre) notes to a mono signal peaking at -1 dBFS."""
    if not events:
        return np.zeros(int(tail_s * sr), dtype=np.float32)
    total = max(e for _, e, _, _ in events) + tail_s
    out = np.zeros(int(total * sr))
    for start, end, midi, timbre in events:
        harmonics, decay, attack, gain = TIMBRES[timbre]
        a = max(0, int(start * sr))
        n = max(1, int((end - start) * sr))
        out[a:a + n] += gain * _tone(midi, n, sr, harmonics, decay, attack)[: len(out) - a]
    out /= max(1e-9, np.abs(out).max()) / 0.89
    return out.astype(np.float32)


def render(song: SynthSong, sr: int = 22050, seed: int = 0) -> tuple[np.ndarray, GroundTruth]:
    rng = np.random.default_rng(seed)
    spb = 60.0 / song.bpm
    total_beats = song.lead_in_beats + sum(d for _, d in song.chords)
    n_total = int((total_beats * spb + 1.0) * sr)
    out = np.zeros(n_total)
    truth = GroundTruth(tempo_bpm=song.bpm)

    def span(beat: float, dur: float) -> tuple[int, int]:
        a = int((song.lead_in_beats + beat) * spb * sr)
        return a, min(n_total, a + int(dur * spb * sr))

    beat = 0.0
    for label, dur in song.chords:
        chord = Chord.parse(label)
        a, b = span(beat, dur)
        start = (song.lead_in_beats + beat) * spb
        truth.chords.append((round(start, 4), round(start + dur * spb, 4), chord.to_harte()))
        if chord.root is not None:
            bass, upper = _voicing(chord)
            # comp: re-strike the chord every beat so onsets are clear
            for i in range(int(dur)):
                ca, cb = span(beat + i, 1.0)
                for m in upper:
                    out[ca:cb] += 0.12 * _tone(m, cb - ca, sr, harmonics=4, decay=0.6)
                out[ca:cb] += 0.22 * _tone(bass, cb - ca, sr, harmonics=3, decay=0.8)
        beat += dur

    beat = 0.0
    for midi, dur in song.melody:
        a, b = span(beat, dur)
        if midi is not None:
            start = (song.lead_in_beats + beat) * spb
            truth.notes.append((round(start, 4), round(start + dur * spb * 0.95, 4), midi))
            n_note = int((b - a) * 0.95)
            out[a:a + n_note] += 0.25 * _tone(midi, n_note, sr, harmonics=6, decay=2.0,
                                              attack=0.02)
        beat += dur

    n_beats = int(total_beats - song.lead_in_beats)
    for i in range(n_beats):
        t = (song.lead_in_beats + i) * spb
        truth.beats.append(round(t, 4))
        truth.beat_positions.append(i % song.meter + 1)
        if i % song.meter == 0:
            truth.downbeats.append(round(t, 4))
        if not song.drums:
            continue
        a, _ = span(i, 1.0)
        pos = i % song.meter
        kick_positions = (0, 2) if song.meter == 4 else (0,)
        if pos in kick_positions:                               # kick, accented on beat 1
            n = int(0.25 * sr)
            tt = np.arange(n) / sr
            kick = np.sin(2 * np.pi * (50 + 70 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 12)
            out[a:a + n] += (0.9 if pos == 0 else 0.5) * kick[: n_total - a]
        else:                                                   # snare-ish noise burst
            n = int(0.12 * sr)
            out[a:a + n] += 0.15 * rng.standard_normal(n)[: n_total - a] * np.exp(
                -np.arange(n) / sr * 30)[: n_total - a]

    out /= max(1e-9, np.abs(out).max()) / 0.89  # peak at -1 dBFS
    truth.key = song.key
    return out.astype(np.float32), truth
