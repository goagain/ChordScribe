"""Shared spectral features for key/chord/rhythm stages."""

from __future__ import annotations

import librosa
import numpy as np

ANALYSIS_SR = 22050
HOP = 512


def harmonic_part(y: np.ndarray) -> np.ndarray:
    """Suppress percussive energy (HPSS) — used when no separated stems are available."""
    return librosa.effects.harmonic(y, margin=2.0)


def chroma(y: np.ndarray, sr: int = ANALYSIS_SR, hop: int = HOP) -> np.ndarray:
    """(12, T) CQT chroma, C = row 0."""
    return librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, bins_per_octave=36)


def bass_chroma(y: np.ndarray, sr: int = ANALYSIS_SR, hop: int = HOP) -> np.ndarray:
    """(12, T) chroma of the bass register only (E1..D#3), for inversion detection.

    Two octaves. The first version used three (up to D#4), which let sustained melody
    notes count as "the bass" — found by the Phase 3 eval as majmin_inv << majmin.
    """
    fmin = librosa.note_to_hz("E1")
    n_bins = 24
    c = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=fmin, n_bins=n_bins,
                           bins_per_octave=12))
    first_pc = int(librosa.note_to_midi("E1")) % 12
    out = np.zeros((12, c.shape[1]), dtype=np.float32)
    for i in range(n_bins):
        out[(first_pc + i) % 12] += c[i]
    return out


def frame_times(n_frames: int, sr: int = ANALYSIS_SR, hop: int = HOP) -> np.ndarray:
    return librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop)


def beat_sync(feature: np.ndarray, beat_times: list[float], sr: int = ANALYSIS_SR,
              hop: int = HOP) -> tuple[np.ndarray, np.ndarray]:
    """Average a (d, T) feature between beat boundaries.

    Returns (synced (d, S), boundaries (S+1,)) where column j covers
    [boundaries[j], boundaries[j+1]). Boundaries are 0, every beat inside the signal, and the
    end; column 0 is the lead-in before the first beat (if the first beat isn't at 0).
    """
    n = feature.shape[1]
    duration = n * hop / sr
    inner = [t for t in beat_times if 0.0 < t < duration]
    bounds = np.array([0.0, *inner, duration])
    frames = np.round(bounds * sr / hop).astype(int)
    cols = []
    for a, b in zip(frames[:-1], frames[1:], strict=True):
        a = min(a, n - 1)
        b = min(max(b, a + 1), n)
        cols.append(feature[:, a:b].mean(axis=1))
    return np.stack(cols, axis=1), bounds
