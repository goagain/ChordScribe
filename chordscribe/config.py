"""Pipeline configuration. Defaults are explicit and environment-independent (ADR-007):
a missing optional dependency is an error, never a silent backend switch."""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExtractConfig(_Cfg):
    sample_rate: int = 44100
    max_duration_s: float = Field(default=90.0, gt=0)
    start_s: float = Field(default=0.0, ge=0)
    # 0-based index among the file's audio streams (e.g. KTV videos: 0 = original, 1 = backing
    # track). None = ffmpeg's default stream.
    audio_stream: int | None = Field(default=None, ge=0)


class SeparateConfig(_Cfg):
    backend: Literal["demucs", "passthrough"] = "demucs"
    model: str = "htdemucs"
    shifts: int = Field(default=1, ge=0)    # test-time augmentation; more = better + slower


class RhythmConfig(_Cfg):
    backend: Literal["librosa", "madmom"] = "librosa"
    meters: list[int] = [3, 4]


class KeyConfig(_Cfg):
    hpss: bool = True               # strip percussion when analysing an unseparated mix


class ChordConfig(_Cfg):
    backend: Literal["template_hmm", "madmom"] = "template_hmm"
    vocabulary: Literal["majmin", "sevenths"] = "majmin"
    # Audio for chord AND key analysis (ADR-040): the full mix (percussion removed by HPSS)
    # or the separated bass+other stems. Measured: the mix wins on every item so far.
    source: Literal["mixture", "stems"] = "mixture"
    self_transition: float = Field(default=0.85, gt=0, lt=1)  # HMM: P(same chord next beat)
    temperature: float = Field(default=0.06, gt=0)             # softmax temp. on template scores
    detect_inversions: bool = True
    hpss: bool = True
    top_k: int = Field(default=3, ge=0)


class MelodyConfig(_Cfg):
    backend: Literal["pyin", "crepe"] = "pyin"
    # auto = vocals stem when separated, else the mixture. Use "other" for instrumental
    # leads (e.g. sax), which Demucs puts in the "other" stem.
    source: Literal["auto", "vocals", "other", "mixture"] = "auto"
    fmin_hz: float = 80.0
    fmax_hz: float = 1050.0
    min_note_s: float = 0.08
    voicing_threshold: float = 0.5


class QuantizeConfig(_Cfg):
    subdivision: int = Field(default=4, ge=1)   # 4 = sixteenth notes in x/4
    # Extend a note to the next onset when the gap is at most this many beats (readability:
    # sung notes end early; a lead sheet shouldn't be full of sixteenth rests). 0 = off.
    fill_gaps_beats: float = Field(default=0.5, ge=0)


Instrument = Literal["concert", "alto_sax", "tenor_sax", "bari_sax", "trumpet", "clarinet",
                     "horn"]


class ScoreConfig(_Cfg):
    instrument: Instrument = "concert"
    pdf: bool = True


class LLMTierConfig(_Cfg):
    models: list[str]                       # fallback chain, first = preferred
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    max_tokens: int = 16000


class LLMConfig(_Cfg):
    """Gateway settings (ADR-033)."""

    provider: Literal["anthropic", "heuristic", "replay", "scripted"] = "anthropic"
    replay_dir: Path | None = None          # replay provider: request/response files
    cheap: LLMTierConfig = Field(default_factory=lambda: LLMTierConfig(
        models=["claude-haiku-5-5", "claude-sonnet-5-5"], effort="medium"))
    strong: LLMTierConfig = Field(default_factory=lambda: LLMTierConfig(
        models=["claude-opus-5-5", "claude-sonnet-5-5"], effort="high"))
    max_retries: int = Field(default=4, ge=0)
    backoff_base_s: float = 1.0
    backoff_max_s: float = 30.0
    timeout_s: float = 120.0
    requests_per_minute: float = 50.0
    input_tokens_per_minute: float = 200_000.0
    server_side_fallback: bool = True       # API refusal fallback on Opus/Sonnet 5.5


class AgentConfig(_Cfg):
    """Review / correction loop and harmony explanation (ADR-036/037)."""

    enabled: bool = False
    routing: Literal["cascade", "strong", "cheap"] = "cascade"
    escalate_below: float = Field(default=0.7, ge=0, le=1)   # cascade: overall confidence
    review_threshold: float = Field(default=0.6, ge=0, le=1)  # segment acoustic confidence
    alternative_margin: float = Field(default=0.1, ge=0)
    long_no_chord_s: float = 3.0
    max_segments: int = Field(default=24, ge=1)
    review_key: bool = True
    max_steps: int = Field(default=8, ge=1)
    explain: bool = False
    explain_language: str = "en"
    llm: LLMConfig = Field(default_factory=LLMConfig)


def _default_cache_dir() -> Path:
    return Path(os.environ.get("CHORDSCRIBE_CACHE_DIR", ".cache/chordscribe"))


class PipelineConfig(_Cfg):
    cache_dir: Path = Field(default_factory=_default_cache_dir)
    device: str = "auto"
    extract: ExtractConfig = Field(default_factory=ExtractConfig)
    separate: SeparateConfig = Field(default_factory=SeparateConfig)
    rhythm: RhythmConfig = Field(default_factory=RhythmConfig)
    key: KeyConfig = Field(default_factory=KeyConfig)
    chords: ChordConfig = Field(default_factory=ChordConfig)
    melody: MelodyConfig = Field(default_factory=MelodyConfig)
    quantize: QuantizeConfig = Field(default_factory=QuantizeConfig)
    score: ScoreConfig = Field(default_factory=ScoreConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)

    def output_hash(self) -> str:
        """Hash of everything that changes outputs: excludes the cache location, device
        preference and PDF export; a disabled agent changes nothing (ADR-028)."""
        data = self.model_dump(mode="json", exclude={"cache_dir", "device"})
        data["score"] = {k: v for k, v in data["score"].items() if k != "pdf"}
        if not self.agent.enabled:
            data.pop("agent", None)
        else:
            data["agent"]["llm"].pop("replay_dir", None)
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    @classmethod
    def from_toml(cls, path: Path) -> PipelineConfig:
        with path.open("rb") as f:
            return cls.model_validate(tomllib.load(f))
