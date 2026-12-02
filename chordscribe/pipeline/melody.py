"""Stage 6 — lead melody as notes (ADR-010).

Both backends (``pyin`` on CPU, ``crepe`` GPU-preferring) produce a pitch curve; the shared,
pure ``segment_notes`` turns it into notes.
"""

from __future__ import annotations

from typing import Any

import librosa
import numpy as np
from scipy.ndimage import median_filter

from chordscribe.config import MelodyConfig
from chordscribe.pipeline.audio_io import load_audio
from chordscribe.pipeline.base import Stage, StageContext, StageError
from chordscribe.pipeline.models import Melody, MelodyInput, Note, Resource

PYIN_SR = 22050
PYIN_HOP = 256


def segment_notes(
    times: np.ndarray,
    f0_hz: np.ndarray,
    voiced_prob: np.ndarray,
    *,
    voicing_threshold: float = 0.5,
    min_note_s: float = 0.08,
    median_frames: int = 5,
) -> list[Note]:
    """Pitch curve -> notes.

    1. Frames are voiced if f0 > 0 and voiced_prob >= threshold.
    2. Within each voiced run: median-filter the MIDI curve (kills octave blips / vibrato
       wobble) and round to semitones.
    3. Split the run where the rounded pitch changes; pieces shorter than ``min_note_s`` are
       absorbed into the previous piece (so a short glide doesn't become its own note).
    4. Note pitch = rounded median of its frames; confidence = mean voiced_prob.
    """
    times = np.asarray(times, dtype=float)
    if len(times) < 2:
        return []
    hop = float(np.median(np.diff(times)))
    voiced = (np.nan_to_num(f0_hz) > 0) & (np.nan_to_num(voiced_prob) >= voicing_threshold)
    midi = np.full(len(times), np.nan)
    midi[voiced] = 69.0 + 12.0 * np.log2(f0_hz[voiced] / 440.0)
    min_frames = max(1, int(round(min_note_s / hop)))

    notes: list[Note] = []
    for run_start, run_end in _runs(voiced):
        seg = midi[run_start:run_end]
        if len(seg) >= median_frames:
            seg = median_filter(seg, size=median_frames, mode="nearest")
        rounded = np.round(seg).astype(int)

        # pieces of constant rounded pitch: list of [start, end) relative to run
        pieces: list[list[int]] = []
        p0 = 0
        for i in range(1, len(rounded) + 1):
            if i == len(rounded) or rounded[i] != rounded[p0]:
                if pieces and (i - p0) < min_frames:
                    pieces[-1][1] = i          # absorb short piece into previous
                else:
                    pieces.append([p0, i])
                p0 = i
        for a, b in pieces:
            if b - a < min_frames:
                continue
            s, e = run_start + a, run_start + b
            notes.append(Note(
                start=round(float(times[s]), 4),
                end=round(float(times[e - 1] + hop), 4),
                pitch=int(np.clip(np.round(np.median(seg[a:b])), 0, 127)),
                confidence=round(float(np.clip(np.nanmean(voiced_prob[s:e]), 0, 1)), 4),
            ))
    return _merge_repeated(notes, max_gap=hop * 1.5)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of consecutive True values."""
    padded = np.concatenate([[False], mask, [False]]).astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def _merge_repeated(notes: list[Note], max_gap: float) -> list[Note]:
    """Join same-pitch notes separated only by a dropout of a frame or so."""
    out: list[Note] = []
    for n in notes:
        if out and out[-1].pitch == n.pitch and n.start - out[-1].end <= max_gap:
            prev = out[-1]
            out[-1] = prev.model_copy(update={"end": n.end,
                                              "confidence": (prev.confidence + n.confidence) / 2})
        else:
            out.append(n)
    return out


class MelodyStage(Stage[MelodyInput, Melody]):
    name = "melody"
    version = "1"
    output_model = Melody

    def __init__(self, config: MelodyConfig) -> None:
        self.config = config

    @property
    def resource(self) -> Resource:
        return "gpu" if self.config.backend == "crepe" else "cpu"

    def config_fingerprint(self) -> dict[str, Any]:
        # `source` picks the input stem (runner's job); it's already reflected in the input hash.
        return self.config.model_dump(exclude={"source"})

    def run(self, inp: MelodyInput, ctx: StageContext) -> Melody:
        path = ctx.resolve(inp.audio.path)
        if self.config.backend == "crepe":
            times, f0, prob = self._f0_crepe(path, ctx)
        else:
            times, f0, prob = self._f0_pyin(path)
        np.savez_compressed(ctx.artifact_path("f0.npz"), times=times, f0=f0, voiced_prob=prob)
        notes = segment_notes(times, f0, prob, voicing_threshold=self.config.voicing_threshold,
                              min_note_s=self.config.min_note_s)
        return Melody(notes=notes, backend=self.config.backend,
                      f0_path=ctx.artifact_ref("f0.npz"))

    def _f0_pyin(self, path: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y, sr = load_audio(path, sr=PYIN_SR)
        f0, _, prob = librosa.pyin(y, fmin=self.config.fmin_hz, fmax=self.config.fmax_hz,
                                   sr=sr, frame_length=2048, hop_length=PYIN_HOP)
        times = librosa.times_like(f0, sr=sr, hop_length=PYIN_HOP)
        return times, np.nan_to_num(f0), np.nan_to_num(prob)

    def _f0_crepe(self, path: Any, ctx: StageContext) -> tuple[np.ndarray, np.ndarray,
                                                               np.ndarray]:
        try:
            import torch
            import torchcrepe
        except ImportError as e:
            raise StageError("CREPE is not installed: `uv sync --extra crepe`") from e
        y, sr = load_audio(path, sr=16000)
        hop = 160  # 10 ms
        f0, periodicity = torchcrepe.predict(
            torch.from_numpy(y)[None], sr, hop, self.config.fmin_hz, self.config.fmax_hz,
            model="full", return_periodicity=True, batch_size=512, device=ctx.device)
        periodicity = torchcrepe.filter.median(periodicity, 3)
        f0 = f0[0].cpu().numpy()
        prob = periodicity[0].cpu().numpy()
        times = np.arange(len(f0)) * hop / sr
        return times, f0, prob
