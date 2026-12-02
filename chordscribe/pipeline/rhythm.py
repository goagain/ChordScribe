"""Stage 3 — beats, downbeats, tempo, meter (ADR-007).

Backends:
* ``librosa`` (default): dynamic-programming beat tracker + ``infer_downbeats`` below.
* ``madmom``: RNN downbeat activations + DBN bar tracking (``--extra madmom``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import librosa
import numpy as np

from chordscribe.config import RhythmConfig
from chordscribe.pipeline import features
from chordscribe.pipeline.audio_io import load_audio
from chordscribe.pipeline.base import Stage, StageContext, StageError
from chordscribe.pipeline.models import BeatGrid, RhythmInput, TimeSignature

FALLBACK_BPM = 120.0
MIN_BEATS = 4


def _zscore(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-9 else np.zeros_like(x)


def infer_downbeats(accents: np.ndarray, meters: Sequence[int] = (3, 4),
                    prior_4_4: float = 0.05) -> tuple[int, int, float]:
    """Choose meter and downbeat phase from per-beat accent strength.

    For each meter m and phase p, the score is the mean accent of beats p, p+m, p+2m...
    minus the mean accent of all other beats. A small prior favours 4/4 (most popular music).
    Returns (meter, phase, confidence) where confidence in [0, 1] is the normalised margin
    between the best and second-best hypothesis.
    """
    if len(accents) < 2 * max(meters):
        return 4, 0, 0.0
    hyps: list[tuple[float, int, int]] = []
    for m in meters:
        for p in range(m):
            mask = np.zeros(len(accents), dtype=bool)
            mask[p::m] = True
            score = accents[mask].mean() - accents[~mask].mean()
            if m == 4:
                score += prior_4_4
            hyps.append((float(score), m, p))
    hyps.sort(reverse=True)
    (best, m, p), (second, _, _) = hyps[0], hyps[1]
    confidence = float(np.clip((best - second) / (abs(best) + 1e-9), 0.0, 1.0))
    return m, p, confidence


def beat_accents(y: np.ndarray, sr: int, beat_times: np.ndarray) -> np.ndarray:
    """Per-beat accent = z(low-frequency onset strength) + z(harmonic change into the beat)."""
    hop = features.HOP
    mel = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=hop, n_mels=64, fmax=8000)
    mel_freqs = librosa.mel_frequencies(n_mels=64, fmax=8000)
    low = librosa.power_to_db(mel[mel_freqs < 200])
    low_onset = librosa.onset.onset_strength(S=low, sr=sr, hop_length=hop)
    beat_frames = librosa.time_to_frames(beat_times, sr=sr, hop_length=hop)
    beat_frames = np.clip(beat_frames, 0, len(low_onset) - 1)
    # max over a small window around each beat to tolerate tracker jitter
    low_at_beat = np.array([low_onset[max(0, f - 2): f + 3].max() for f in beat_frames])

    chroma, _ = features.beat_sync(features.chroma(y, sr), list(beat_times), sr=sr)
    chroma = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-9)
    # column j+1 starts at beat j (column 0 is the lead-in)
    cos = np.sum(chroma[:, 1:] * chroma[:, :-1], axis=0)
    change = 1.0 - cos
    change = change[: len(beat_times)]
    if len(change) < len(beat_times):
        change = np.pad(change, (0, len(beat_times) - len(change)))
    return _zscore(low_at_beat) + _zscore(change)


def _fallback_grid(duration: float) -> BeatGrid:
    period = 60.0 / FALLBACK_BPM
    beats = list(np.arange(0.0, duration, period))
    return BeatGrid(beats=beats, beat_positions=[i % 4 + 1 for i in range(len(beats))],
                    tempo_bpm=FALLBACK_BPM, time_signature=TimeSignature(), confidence=0.0,
                    backend="fallback")


class RhythmStage(Stage[RhythmInput, BeatGrid]):
    name = "rhythm"
    version = "1"
    output_model = BeatGrid

    def __init__(self, config: RhythmConfig) -> None:
        self.config = config

    def config_fingerprint(self) -> dict[str, Any]:
        return self.config.model_dump()

    def run(self, inp: RhythmInput, ctx: StageContext) -> BeatGrid:
        if self.config.backend == "madmom":
            grid = self._run_madmom(inp, ctx)
        else:
            grid = self._run_librosa(inp, ctx)
        if grid is None:
            ctx.log.warning("No reliable beat found; using a %d BPM 4/4 grid", FALLBACK_BPM)
            return _fallback_grid(inp.audio.duration_s)
        return grid

    def _run_librosa(self, inp: RhythmInput, ctx: StageContext) -> BeatGrid | None:
        y, sr = load_audio(ctx.resolve(inp.audio.path), sr=features.ANALYSIS_SR)
        return librosa_beat_grid(y, sr, self.config.meters)

    def _run_madmom(self, inp: RhythmInput, ctx: StageContext) -> BeatGrid | None:
        y, sr = load_audio(ctx.resolve(inp.audio.path), sr=44100)
        return madmom_beat_grid(y, sr, self.config.meters)


# Public so the annotation aligner (Phase 2) reuses exactly the pipeline's beat tracking.
def librosa_beat_grid(y: np.ndarray, sr: int, meters: Sequence[int] = (3, 4)) -> BeatGrid | None:
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=features.HOP)
    _, beat_times = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr,
                                            hop_length=features.HOP, units="time")
    beat_times = np.asarray(beat_times, dtype=float)
    if len(beat_times) < MIN_BEATS:
        return None
    tempo = 60.0 / float(np.median(np.diff(beat_times)))
    accents = beat_accents(y, sr, beat_times)
    meter, phase, conf = infer_downbeats(accents, meters)
    positions = [((i - phase) % meter) + 1 for i in range(len(beat_times))]
    return BeatGrid(beats=[round(float(t), 4) for t in beat_times],
                    beat_positions=positions, tempo_bpm=round(tempo, 2),
                    time_signature=TimeSignature(numerator=meter, denominator=4),
                    confidence=conf, backend="librosa")


def madmom_beat_grid(y: np.ndarray, sr: int, meters: Sequence[int] = (3, 4)) -> BeatGrid | None:
    """Expects 44.1 kHz mono."""
    try:
        from madmom.audio.signal import Signal
        from madmom.features.downbeats import DBNDownBeatTrackingProcessor, RNNDownBeatProcessor
    except ImportError as e:
        raise StageError("madmom is not installed: `uv sync --extra madmom`") from e
    act = RNNDownBeatProcessor()(Signal(y, sample_rate=sr))
    tracked = DBNDownBeatTrackingProcessor(beats_per_bar=list(meters), fps=100)(act)
    if len(tracked) < MIN_BEATS:
        return None
    beat_times = tracked[:, 0].astype(float)
    positions = tracked[:, 1].astype(int).tolist()
    meter = int(max(positions))
    tempo = 60.0 / float(np.median(np.diff(beat_times)))
    # DBN gives no calibrated confidence; use mean downbeat activation at downbeats.
    frames = np.clip((beat_times * 100).astype(int), 0, len(act) - 1)
    down = np.array(positions) == 1
    conf = float(np.clip(act[frames[down], 1].mean(), 0.0, 1.0)) if down.any() else 0.0
    return BeatGrid(beats=[round(float(t), 4) for t in beat_times], beat_positions=positions,
                    tempo_bpm=round(tempo, 2),
                    time_signature=TimeSignature(numerator=meter, denominator=4),
                    confidence=conf, backend="madmom")
