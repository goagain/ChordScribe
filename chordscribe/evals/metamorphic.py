"""Metamorphic eval: transposition consistency — needs no labels (ADR-030).

Pitch-shift the input by k semitones; a consistent recognizer's chords and key should move by
exactly k. Agreement = majmin overlap between transpose(est(original), k) and
est(shifted). Works on any item, including silver or unlabelled recordings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa

from chordscribe.config import PipelineConfig
from chordscribe.evals.metrics import chord_metrics
from chordscribe.pipeline.audio_io import load_audio, save_wav
from chordscribe.pipeline.base import Storage
from chordscribe.pipeline.runner import run_pipeline
from chordscribe.theory import Chord


def transposition_consistency(audio_path: Path, config: PipelineConfig,
                              semitones: list[int]) -> list[dict[str, Any]]:
    original = run_pipeline(audio_path, config)
    storage = Storage(config.cache_dir)
    extracted = storage.resolve(original.audio.path)        # windowed 44.1 kHz stereo WAV
    y, sr = load_audio(extracted, mono=False)
    window = original.audio.duration_s

    data = config.model_dump()
    data["extract"]["audio_stream"] = None                  # the shifted file has one stream
    shifted_cfg = PipelineConfig.model_validate(data)

    results = []
    for k in semitones:
        out = storage.root / "metamorphic" / f"{original.audio.sha256[:16]}_{k:+d}.wav"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            save_wav(out, librosa.effects.pitch_shift(y, sr=sr, n_steps=k), sr)
        shifted = run_pipeline(out, shifted_cfg)
        expected = [(s.start, s.end, Chord.parse(s.label).transpose(k).to_harte())
                    for s in original.chords.segments]
        got = [(s.start, s.end, s.label) for s in shifted.chords.segments]
        agreement = chord_metrics(expected, got, window)["chord_majmin"]
        key_ok = ((original.key.tonic_pc + k) % 12 == shifted.key.tonic_pc
                  and original.key.mode == shifted.key.mode)
        results.append({"semitones": k,
                        "chord_agreement": None if agreement is None else round(agreement, 4),
                        "key_consistent": key_ok})
    return results
