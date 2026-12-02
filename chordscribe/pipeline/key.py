"""Stage 4 — global key via Krumhansl–Schmuckler profile correlation (ADR-008)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from chordscribe.config import KeyConfig
from chordscribe.pipeline import features
from chordscribe.pipeline.audio_io import load_mix
from chordscribe.pipeline.base import Stage, StageContext
from chordscribe.pipeline.models import KeyEstimate, KeyInput
from chordscribe.theory import key_tonic_name

# Krumhansl & Kessler (1982) probe-tone profiles, tonic first.
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def estimate_key(chroma_profile: np.ndarray) -> tuple[int, Literal["major", "minor"],
                                                       dict[str, float], float]:
    """Correlate a 12-d pitch-class profile with all 24 rotated key profiles.

    Returns (tonic_pc, mode, scores, confidence); confidence is the gap between the best and
    second-best correlation, scaled to [0, 1] (a gap of 0.2 or more counts as certain).
    """
    profile = np.asarray(chroma_profile, dtype=float)
    scores: dict[str, float] = {}
    best: tuple[float, int, Literal["major", "minor"]] = (-2.0, 0, "major")
    for mode, template in (("major", KK_MAJOR), ("minor", KK_MINOR)):
        for tonic in range(12):
            r = float(np.corrcoef(profile, np.roll(template, tonic))[0, 1])
            if np.isnan(r):
                r = 0.0
            scores[f"{key_tonic_name(tonic, mode)} {mode}"] = round(r, 4)  # type: ignore[arg-type]
            if r > best[0]:
                best = (r, tonic, mode)  # type: ignore[assignment]
    ranked = sorted(scores.values(), reverse=True)
    confidence = float(np.clip((ranked[0] - ranked[1]) / 0.2, 0.0, 1.0))
    return best[1], best[2], scores, confidence


class KeyStage(Stage[KeyInput, KeyEstimate]):
    name = "key"
    version = "1"
    output_model = KeyEstimate

    def __init__(self, config: KeyConfig) -> None:
        self.config = config

    def config_fingerprint(self) -> dict[str, Any]:
        return self.config.model_dump()

    def run(self, inp: KeyInput, ctx: StageContext) -> KeyEstimate:
        y = load_mix([ctx.resolve(a.path) for a in inp.audio], sr=features.ANALYSIS_SR)
        if self.config.hpss and inp.is_mixture:
            y = features.harmonic_part(y)
        profile = features.chroma(y).mean(axis=1)
        tonic, mode, scores, conf = estimate_key(profile)
        return KeyEstimate(tonic=key_tonic_name(tonic, mode), tonic_pc=tonic, mode=mode,
                           confidence=conf, scores=scores)
