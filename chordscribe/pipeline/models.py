"""Typed input/output contracts for every pipeline stage.

Read this file first: it *is* the data-flow of the system (see docs/ARCHITECTURE.md).

Conventions
-----------
* Times are seconds (float) unless a field name says ``_beats``.
* Audio enters the graph only via ``FileRef`` / ``AudioRef``, which carry a ``sha256`` of the
  content. Cache keys ignore every ``path`` field (ADR-004), so keys depend on content only.
* ``AudioRef.path`` and other artifact paths are **relative to the storage root** (the cache
  root) so the same cache works from the NAS and the GPU desktop (ADR-014).
* Stage *parameters* (backend, thresholds) live in stage config, not in these inputs; inputs
  are data only.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

Resource = Literal["cpu", "gpu"]


class Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _drop_computed_fields(cls, data: Any) -> Any:
        """Computed fields are serialized for readability; ignore them when loading so every
        contract round-trips through JSON (cache entries, analysis.json) under extra=forbid."""
        if isinstance(data, dict) and cls.model_computed_fields:
            return {k: v for k, v in data.items() if k not in cls.model_computed_fields}
        return data


# --------------------------------------------------------------------------- audio refs
class FileRef(Contract):
    """A user-supplied input file (outside the cache). ``path`` may be absolute."""

    path: str
    sha256: str


class AudioRef(Contract):
    """A WAV artifact inside storage."""

    path: str  # relative to storage root
    sha256: str
    sample_rate: int
    channels: int
    duration_s: float


# --------------------------------------------------------------------------- extract
class ExtractInput(Contract):
    source: FileRef


# --------------------------------------------------------------------------- separate
class SeparateInput(Contract):
    audio: AudioRef


class Stems(Contract):
    mixture: AudioRef
    vocals: AudioRef | None = None
    bass: AudioRef | None = None
    drums: AudioRef | None = None
    other: AudioRef | None = None
    separated: bool
    backend: str

    def harmonic(self) -> list[AudioRef]:
        """Audio for chord/key analysis: bass + other when separated, else the mixture."""
        if self.separated and self.bass is not None and self.other is not None:
            return [self.bass, self.other]
        return [self.mixture]

    def melody_source(self, preference: str = "auto") -> AudioRef:
        """Audio for lead-melody tracking. ``auto`` = vocals when separated, else mixture.
        A requested stem that doesn't exist (not separated) falls back to the mixture."""
        name = "vocals" if preference == "auto" else preference
        stem = getattr(self, name, None) if name != "mixture" else None
        return stem if (self.separated and stem is not None) else self.mixture


# --------------------------------------------------------------------------- rhythm
class TimeSignature(Contract):
    numerator: int = 4
    denominator: int = 4

    def __str__(self) -> str:
        return f"{self.numerator}/{self.denominator}"


class RhythmInput(Contract):
    audio: AudioRef


class BeatGrid(Contract):
    beats: list[float]                 # beat times (s)
    beat_positions: list[int]          # 1 = downbeat, 2..numerator, same length as beats
    tempo_bpm: float
    time_signature: TimeSignature
    confidence: float = Field(ge=0.0, le=1.0)
    backend: str

    @computed_field  # type: ignore[prop-decorator]
    @property
    def downbeats(self) -> list[float]:
        return [t for t, p in zip(self.beats, self.beat_positions, strict=True) if p == 1]


# --------------------------------------------------------------------------- key
class KeyInput(Contract):
    audio: list[AudioRef]               # summed before analysis
    is_mixture: bool                    # True = unseparated mix (stage may strip percussion)


class KeyEstimate(Contract):
    tonic: str                          # spelled tonic, e.g. "Eb"
    tonic_pc: int = Field(ge=0, le=11)
    mode: Literal["major", "minor"]
    confidence: float = Field(ge=0.0, le=1.0)
    scores: dict[str, float]            # all 24 keys -> correlation, e.g. {"C major": 0.81, ...}

    @property
    def label(self) -> str:
        return f"{self.tonic} {self.mode}"


# --------------------------------------------------------------------------- chords
class ChordInput(Contract):
    audio: list[AudioRef]               # summed before analysis
    is_mixture: bool
    beats: BeatGrid


class ChordAlternative(Contract):
    label: str
    score: float


class ChordSegment(Contract):
    start: float
    end: float
    label: str                          # Harte, "N" = no chord
    confidence: float = Field(ge=0.0, le=1.0)
    alternatives: list[ChordAlternative] = []   # top-k other candidates (Phase 4 correction)


class ChordSequence(Contract):
    segments: list[ChordSegment]
    backend: str
    vocabulary: str


# --------------------------------------------------------------------------- melody
class MelodyInput(Contract):
    audio: AudioRef


class Note(Contract):
    start: float
    end: float
    pitch: int = Field(ge=0, le=127)    # MIDI
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    velocity: int = Field(ge=1, le=127, default=80)


class Melody(Contract):
    notes: list[Note]
    backend: str
    f0_path: str | None = None          # .npz with times/f0/voiced_prob (f0 backends only)


# --------------------------------------------------------------------------- quantize
class QuantizeInput(Contract):
    melody: Melody
    chords: ChordSequence
    beats: BeatGrid


class QNote(Contract):
    onset_beats: float                  # beats from score start (bar 1, beat 1)
    duration_beats: float
    pitch: int


class QChord(Contract):
    onset_beats: float
    duration_beats: float
    label: str


class QuantizedScore(Contract):
    notes: list[QNote]
    chords: list[QChord]
    time_signature: TimeSignature
    tempo_bpm: float
    subdivision: int                    # grid = 1/subdivision of a beat
    origin_beat_index: int              # index into BeatGrid.beats that is score beat 0
    total_beats: float                  # padded to a whole number of bars


# --------------------------------------------------------------------------- score
class ScoreInput(Contract):
    quantized: QuantizedScore
    key: KeyEstimate
    melody: Melody                      # unquantized, for the audio-aligned MIDI
    title: str = "ChordScribe transcription"


class ScoreArtifacts(Contract):
    musicxml_path: str
    midi_path: str
    pdf_path: str | None = None
    transposed_musicxml_path: str | None = None
    instrument: str = "concert"


# --------------------------------------------------------------------------- review (Phase 4)
class LLMUsage(Contract):
    """Per-run summary of gateway calls."""

    provider: str = "none"
    calls: int = 0
    failed_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = 0.0
    by_model: dict[str, dict[str, float]] = {}

    @classmethod
    def from_records(cls, provider: str, records: list[Any]) -> LLMUsage:
        by_model: dict[str, dict[str, float]] = {}
        for r in records:
            m = by_model.setdefault(r.served_model or r.requested_model,
                                    {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                                     "cost_usd": 0.0})
            m["calls"] += 1
            m["input_tokens"] += r.input_tokens
            m["output_tokens"] += r.output_tokens
            m["cost_usd"] = round(m["cost_usd"] + (r.cost_usd or 0.0), 6)
        # A successful call with an unknown price makes the total unknown, not too low.
        unknown = any(r.cost_usd is None and r.error is None for r in records)
        cost = None if unknown else round(sum(r.cost_usd or 0.0 for r in records), 6)
        return cls(provider=provider, calls=len(records),
                   failed_calls=sum(r.error is not None for r in records),
                   input_tokens=sum(r.input_tokens for r in records),
                   output_tokens=sum(r.output_tokens for r in records),
                   cache_read_tokens=sum(r.cache_read_tokens for r in records),
                   cache_write_tokens=sum(r.cache_write_tokens for r in records),
                   cost_usd=cost, by_model=by_model)


class ReviewInput(Contract):
    chords: ChordSequence
    key: KeyEstimate
    beats: BeatGrid
    audio: list[AudioRef]               # harmonic audio, for the agent's evidence tools
    is_mixture: bool


class Correction(Contract):
    """One reviewed decision, applied or not, with everything needed to evaluate it."""

    kind: Literal["chord", "key"]
    segment_id: int | None = None
    start: float | None = None
    end: float | None = None
    before: str
    after: str
    candidates: list[str] = []
    acoustic_confidence: float | None = None
    llm_confidence: float
    rationale: str
    applied: bool
    reject_reason: str | None = None
    model: str
    prompt: str | None = None
    tool_calls: list[str] = []


class ReviewResult(Contract):
    chords: ChordSequence               # after applied corrections
    key: KeyEstimate
    raw_chords: ChordSequence           # recognizer output, for evaluation
    raw_key: KeyEstimate
    corrections: list[Correction]
    flagged_segments: int
    candidates: dict[int, list[str]] = {}   # flagged segment id -> allowed labels (oracle eval)
    tier: str | None = None             # tier whose answer was used
    escalated: bool = False
    prompt: str | None = None
    usage: LLMUsage = LLMUsage()
    skipped_reason: str | None = None


# --------------------------------------------------------------------------- harmony (Phase 4)
class HarmonyInput(Contract):
    chords: ChordSequence
    key: KeyEstimate


class RomanChord(Contract):
    start: float
    end: float
    label: str
    roman: str                          # e.g. "V65", "bVII", "ii"
    degree: str                         # jianpu scale-degree digit, e.g. "6", "b7"
    function: str | None = None         # "borrowed", "V/vi", ...


class PatternMatch(Contract):
    name: str
    digits: str                         # e.g. "4536251"
    start: float
    end: float


class KeyRegion(Contract):
    start: float
    end: float
    key: str
    strength: float


class HarmonyReport(Contract):
    key: str
    chords: list[RomanChord]
    patterns: list[PatternMatch]
    borrowed: list[int]                 # indices into chords
    secondary_dominants: list[int]
    modulations: list[KeyRegion]
    explanation: str | None = None
    explanation_model: str | None = None
    usage: LLMUsage = LLMUsage()


# --------------------------------------------------------------------------- run report
class StageRun(Contract):
    name: str
    version: str
    cache_key: str
    cache_hit: bool
    duration_s: float
    resource: Resource
    device: str                         # device that computed the output — on a cache hit, the
                                        # producer's device (ADR-013: CPU vs GPU outputs differ)


class RunReport(Contract):
    chordscribe_version: str
    started_at: datetime
    source_sha256: str
    device: str
    config: dict[str, object]
    stages: list[StageRun]


class AnalysisResult(Contract):
    """Everything the pipeline produced; written to analysis.json."""

    source_name: str
    audio: AudioRef
    beats: BeatGrid
    key: KeyEstimate
    chords: ChordSequence
    melody: Melody
    quantized: QuantizedScore
    score: ScoreArtifacts
    report: RunReport
    review: ReviewResult | None = None  # Phase 4: LLM correction loop (agent.enabled)
    harmony: HarmonyReport | None = None
