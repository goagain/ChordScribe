"""Evidence tools for the review agent (ADR-032). They wrap pipeline stages and features and
return measurements, never decisions. Schemas are strict (all fields required)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import librosa
import numpy as np
from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from chordscribe.config import ChordConfig
from chordscribe.observability.payloads import PayloadStore
from chordscribe.observability.tracing import traced
from chordscribe.pipeline import features
from chordscribe.pipeline.audio_io import load_mix
from chordscribe.pipeline.base import Storage
from chordscribe.pipeline.chords import (
    build_templates,
    emission_probs,
    segments_from_states,
    viterbi_decode,
)
from chordscribe.pipeline.models import ReviewInput
from chordscribe.theory import Chord, name_to_pc, pc_to_name
from chordscribe.theory.roman import roman_numeral


def _tool_result(result: tuple[str, bool], span: Span) -> None:
    if result[1]:
        span.set_status(Status(StatusCode.ERROR, result[0][:200]))


_RANGE = {"start": {"type": "number", "description": "Start time in seconds"},
          "end": {"type": "number", "description": "End time in seconds"}}


def _schema(props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": list(props),
            "additionalProperties": False}


TOOL_DEFS: list[dict[str, Any]] = [
    {"name": "segment_profile",
     "description": "Measure the audio between start and end: the strongest pitch classes "
                    "(with relative weights), the strongest bass notes, and loudness relative "
                    "to the loudest part of the song. Use it to check which chord the notes "
                    "actually support.",
     "input_schema": _schema(dict(_RANGE))},
    {"name": "rerun_chords",
     "description": "Re-run the chord recognizer on a time range with different settings. "
                    "vocabulary 'sevenths' adds 7, maj7, min7 and dim chords; "
                    "allow_no_chord=false forbids the 'N' label. Returns segments with "
                    "confidence and acoustic alternatives.",
     "input_schema": _schema({**_RANGE,
                              "vocabulary": {"type": "string", "enum": ["majmin", "sevenths"]},
                              "allow_no_chord": {"type": "boolean"}})},
    {"name": "beat_grid",
     "description": "Beat times and bar positions (1 = downbeat) between start and end, plus "
                    "the tempo. Chord changes usually fall on downbeats or mid-bar.",
     "input_schema": _schema(dict(_RANGE))},
    {"name": "key_scores",
     "description": "Correlation of the whole recording's pitch content with all 24 keys, "
                    "top 6. Close scores between relative major/minor mean the audio alone "
                    "can't decide.",
     "input_schema": _schema({})},
    {"name": "roman_numerals",
     "description": "Roman numerals of chord labels (Harte syntax, e.g. 'A:min', 'G:7') in a "
                    "key such as 'C major' or 'A minor'.",
     "input_schema": _schema({"labels": {"type": "array", "items": {"type": "string"}},
                              "key": {"type": "string"}})},
    {"name": "transpose",
     "description": "Transpose chord labels by a number of semitones.",
     "input_schema": _schema({"labels": {"type": "array", "items": {"type": "string"}},
                              "semitones": {"type": "integer"}})},
]


@dataclass
class ToolContext:
    storage: Storage
    inp: ReviewInput
    chord_config: ChordConfig
    log: list[str] = field(default_factory=list)
    _feat: dict[str, np.ndarray] = field(default_factory=dict)

    # ------------------------------------------------------------------ features (lazy)
    def _features(self) -> dict[str, np.ndarray]:
        if not self._feat:
            sr = features.ANALYSIS_SR
            y = load_mix([self.storage.resolve(a.path) for a in self.inp.audio], sr=sr)
            y_h = features.harmonic_part(y) if (self.chord_config.hpss and self.inp.is_mixture) \
                else y
            self._feat = {"chroma": features.chroma(y_h, sr),
                          "bass": features.bass_chroma(y_h, sr),
                          "rms": librosa.feature.rms(y=y, hop_length=features.HOP)[0]}
        return self._feat

    @staticmethod
    def _frames(start: float, end: float, n: int) -> tuple[int, int]:
        f0 = int(np.clip(start * features.ANALYSIS_SR / features.HOP, 0, n - 1))
        f1 = int(np.clip(end * features.ANALYSIS_SR / features.HOP, f0 + 1, n))
        return f0, f1

    # ------------------------------------------------------------------ tools
    def segment_profile(self, start: float, end: float) -> dict[str, Any]:
        f = self._features()
        f0, f1 = self._frames(start, end, f["chroma"].shape[1])
        pcp = f["chroma"][:, f0:f1].mean(axis=1)
        pcp = pcp / (float(np.max(pcp)) + 1e-9)
        bass = f["bass"][:, f0:f1].mean(axis=1)
        bass = bass / (float(np.max(bass)) + 1e-9)
        loud = 20 * np.log10(f["rms"][f0:f1].mean() + 1e-9) \
            - 20 * np.log10(f["rms"].max() + 1e-9)
        top = np.argsort(-pcp)[:6]
        btop = np.argsort(-bass)[:2]
        return {"pitch_classes": [{"note": pc_to_name(int(i)), "weight": round(float(pcp[i]), 2)}
                                  for i in top],
                "bass": [{"note": pc_to_name(int(i)), "weight": round(float(bass[i]), 2)}
                         for i in btop],
                "loudness_db": round(float(loud), 1)}

    def rerun_chords(self, start: float, end: float, vocabulary: str,
                     allow_no_chord: bool) -> dict[str, Any]:
        f = self._features()
        f0, f1 = self._frames(start, end, f["chroma"].shape[1])
        t0 = f0 * features.HOP / features.ANALYSIS_SR
        beats = [b - t0 for b in self.inp.beats.beats if start < b < end]
        chroma, bounds = features.beat_sync(f["chroma"][:, f0:f1], beats)
        bass, _ = features.beat_sync(f["bass"][:, f0:f1], beats)
        chords, templates = build_templates(vocabulary)
        if not allow_no_chord:
            chords, templates = chords[:-1], templates[:-1]
        probs = emission_probs(chroma, templates, self.chord_config.temperature)
        states = viterbi_decode(probs, self.chord_config.self_transition)
        segs = segments_from_states(states, probs, bounds + t0, chords, 3, bass)
        return {"segments": [{"start": s.start, "end": s.end, "label": s.label,
                              "confidence": s.confidence,
                              "alternatives": [f"{a.label} ({a.score:.2f})"
                                               for a in s.alternatives]} for s in segs]}

    def beat_grid(self, start: float, end: float) -> dict[str, Any]:
        b = self.inp.beats
        pairs = [(t, p) for t, p in zip(b.beats, b.beat_positions, strict=True)
                 if start <= t <= end]
        return {"tempo_bpm": b.tempo_bpm, "time_signature": str(b.time_signature),
                "beats": [{"time": t, "position": p} for t, p in pairs]}

    def key_scores(self) -> dict[str, Any]:
        ranked = sorted(self.inp.key.scores.items(), key=lambda kv: -kv[1])[:6]
        return {"estimate": self.inp.key.label,
                "scores": [{"key": k, "correlation": v} for k, v in ranked]}

    @staticmethod
    def roman_numerals(labels: list[str], key: str) -> dict[str, Any]:
        tonic, _, mode = key.partition(" ")
        if mode not in ("major", "minor"):
            raise ValueError("key must look like 'C major' or 'A minor'")
        pc = name_to_pc(tonic)
        return {"numerals": [roman_numeral(Chord.parse(lab), pc, mode)  # type: ignore[arg-type]
                             for lab in labels]}

    @staticmethod
    def transpose(labels: list[str], semitones: int) -> dict[str, Any]:
        return {"labels": [Chord.parse(lab).transpose(semitones).to_harte() for lab in labels]}

    @traced(lambda self, name, args, call_id=None: f"execute_tool {name}",
            attributes=lambda self, name, args, call_id=None: {
                "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name,
                "gen_ai.tool.type": "function", "gen_ai.tool.call.id": call_id},
            on_result=lambda result, span: _tool_result(result, span))
    def execute(self, name: str, args: dict[str, Any],
                call_id: str | None = None) -> tuple[str, bool]:
        """Run a tool; errors become an is_error tool_result instead of crashing the loop.
        Arguments and result go to the payload store, referenced from the span (ADR-043)."""
        span = trace.get_current_span()
        store = PayloadStore(self.storage.root)
        store.attach(span, "chordscribe.payload.tool_arguments", args)
        content, is_error = self._execute(name, args)
        store.attach(span, "chordscribe.payload.tool_result", content)
        return content, is_error

    def _execute(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        self.log.append(f"{name}({json.dumps(args, sort_keys=True)})")
        try:
            fn = getattr(self, name) if name in {t["name"] for t in TOOL_DEFS} else None
            if fn is None:
                return f"Unknown tool {name!r}", True
            return json.dumps(fn(**args)), False
        except (TypeError, ValueError, KeyError) as e:
            return f"Error: {e}", True
