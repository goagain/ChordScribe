"""Stage 5 — chord recognition with timestamps, confidence and alternatives (ADR-009).

``template_hmm`` (default) in four testable steps:
1. beat-synchronous chroma (+ bass chroma, + RMS for silence)
2. emission probabilities: softmax over cosine similarity with binary chord templates
3. Viterbi smoothing with a "stay on the same chord" transition prior
4. merge equal consecutive beats into segments; confidence = mean posterior of the chosen
   chord; alternatives = next-best chords by mean posterior; inversion from bass chroma.
"""

from __future__ import annotations

from typing import Any

import librosa
import numpy as np

from chordscribe.config import ChordConfig
from chordscribe.pipeline import features
from chordscribe.pipeline.audio_io import load_mix
from chordscribe.pipeline.base import Stage, StageContext, StageError
from chordscribe.pipeline.models import (
    ChordAlternative,
    ChordInput,
    ChordSegment,
    ChordSequence,
)
from chordscribe.theory import QUALITY_INTERVALS, Chord, normalize_label

VOCABULARIES: dict[str, tuple[str, ...]] = {
    "majmin": ("maj", "min"),
    "sevenths": ("maj", "min", "7", "maj7", "min7", "dim"),
}
SILENCE_DB = -40.0          # beats this far below the loudest beat are "no chord"
INVERSION_RATIO = 1.5       # bass note must beat the root's bass energy by this factor


def build_templates(vocabulary: str) -> tuple[list[Chord], np.ndarray]:
    """All 12 roots x qualities, plus N (last) with a flat template. Rows are L2-normalised."""
    chords: list[Chord] = []
    rows: list[np.ndarray] = []
    for quality in VOCABULARIES[vocabulary]:
        for root in range(12):
            t = np.zeros(12)
            for iv in QUALITY_INTERVALS[quality]:
                t[(root + iv) % 12] = 1.0
            chords.append(Chord.from_parts(root, quality))
            rows.append(t)
    chords.append(Chord.no_chord())
    rows.append(np.ones(12))
    templates = np.stack(rows)
    return chords, templates / np.linalg.norm(templates, axis=1, keepdims=True)


def emission_probs(beat_chroma: np.ndarray, templates: np.ndarray, temperature: float,
                   silent: np.ndarray | None = None) -> np.ndarray:
    """(K, S) per-beat probability of each template (last row = N)."""
    c = beat_chroma / (np.linalg.norm(beat_chroma, axis=0, keepdims=True) + 1e-9)
    sims = templates @ c                                  # cosine similarity, (K, S)
    logits = sims / temperature
    logits -= logits.max(axis=0, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=0, keepdims=True)
    if silent is not None and silent.any():
        probs[:, silent] = 1e-6
        probs[-1, silent] = 1.0
        probs[:, silent] /= probs[:, silent].sum(axis=0, keepdims=True)
    return probs


def viterbi_decode(probs: np.ndarray, self_transition: float) -> np.ndarray:
    transition = librosa.sequence.transition_loop(probs.shape[0], self_transition)
    return librosa.sequence.viterbi(probs, transition)


def segments_from_states(
    states: np.ndarray,
    probs: np.ndarray,
    bounds: np.ndarray,
    chords: list[Chord],
    top_k: int = 3,
    bass: np.ndarray | None = None,
) -> list[ChordSegment]:
    """Merge runs of equal states into segments with confidence, alternatives, inversion."""
    segments: list[ChordSegment] = []
    start = 0
    for i in range(1, len(states) + 1):
        if i < len(states) and states[i] == states[start]:
            continue
        idx = slice(start, i)
        k = int(states[start])
        mean_p = probs[:, idx].mean(axis=1)
        chord = chords[k]
        if bass is not None and not chord.is_no_chord:
            chord = _apply_inversion(chord, bass[:, idx].mean(axis=1))
        order = [j for j in np.argsort(-mean_p) if j != k][:top_k]
        segments.append(ChordSegment(
            start=round(float(bounds[start]), 4),
            end=round(float(bounds[i]), 4),
            label=chord.to_harte(),
            confidence=round(float(np.clip(mean_p[k], 0.0, 1.0)), 4),
            alternatives=[ChordAlternative(label=chords[j].to_harte(),
                                           score=round(float(mean_p[j]), 4)) for j in order],
        ))
        start = i
    return segments


def _apply_inversion(chord: Chord, bass_profile: np.ndarray) -> Chord:
    assert chord.root is not None
    bass_pc = int(np.argmax(bass_profile))
    if bass_pc == chord.root or bass_pc not in chord.pitch_classes:
        return chord
    if bass_profile[bass_pc] < INVERSION_RATIO * bass_profile[chord.root]:
        return chord
    return Chord.from_parts(chord.root, chord.quality, bass=bass_pc - chord.root)


class ChordStage(Stage[ChordInput, ChordSequence]):
    name = "chords"
    version = "2"  # v2: bass chroma limited to E1-D#3 (inversion fix, ADR-031)
    output_model = ChordSequence

    def __init__(self, config: ChordConfig) -> None:
        self.config = config

    def config_fingerprint(self) -> dict[str, Any]:
        if self.config.backend == "madmom":
            return {"backend": "madmom"}
        return self.config.model_dump()

    def run(self, inp: ChordInput, ctx: StageContext) -> ChordSequence:
        if self.config.backend == "madmom":
            return self._run_madmom(inp, ctx)
        return self._run_template_hmm(inp, ctx)

    def _run_template_hmm(self, inp: ChordInput, ctx: StageContext) -> ChordSequence:
        cfg = self.config
        sr = features.ANALYSIS_SR
        y = load_mix([ctx.resolve(a.path) for a in inp.audio], sr=sr)
        y_h = features.harmonic_part(y) if (cfg.hpss and inp.is_mixture) else y

        beats = inp.beats.beats
        chroma, bounds = features.beat_sync(features.chroma(y_h, sr), beats, sr=sr)
        rms, _ = features.beat_sync(librosa.feature.rms(y=y, hop_length=features.HOP), beats,
                                    sr=sr)
        rms_db = librosa.amplitude_to_db(rms[0], ref=np.max)
        silent = rms_db < SILENCE_DB

        chords, templates = build_templates(cfg.vocabulary)
        probs = emission_probs(chroma, templates, cfg.temperature, silent)
        states = viterbi_decode(probs, cfg.self_transition)
        bass = None
        if cfg.detect_inversions:
            bass, _ = features.beat_sync(features.bass_chroma(y_h, sr), beats, sr=sr)
        segments = segments_from_states(states, probs, bounds, chords, cfg.top_k, bass)
        return ChordSequence(segments=segments, backend="template_hmm",
                             vocabulary=cfg.vocabulary)

    def _run_madmom(self, inp: ChordInput, ctx: StageContext) -> ChordSequence:
        try:
            from madmom.audio.signal import Signal
            from madmom.features.chords import (
                CNNChordFeatureProcessor,
                CRFChordRecognitionProcessor,
            )
        except ImportError as e:
            raise StageError("madmom is not installed: `uv sync --extra madmom`") from e
        y = load_mix([ctx.resolve(a.path) for a in inp.audio], sr=44100)
        feats = CNNChordFeatureProcessor()(Signal(y, sample_rate=44100))
        decoded = CRFChordRecognitionProcessor()(feats)
        # madmom gives no posteriors: confidence 1.0, no alternatives (a Phase 4 limitation).
        segments = [ChordSegment(start=round(float(s), 4), end=round(float(e), 4),
                                 label=normalize_label(str(lab)), confidence=1.0)
                    for s, e, lab in decoded]
        return ChordSequence(segments=segments, backend="madmom", vocabulary="majmin")
