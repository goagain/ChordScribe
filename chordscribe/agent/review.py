"""The correction loop (ADR-036): flag -> agent conversation with tools -> validate -> apply."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Literal

from opentelemetry.trace import Span
from pydantic import BaseModel, ValidationError

from chordscribe.agent.tools import TOOL_DEFS, ToolContext
from chordscribe.config import AgentConfig
from chordscribe.llm.gateway import Gateway
from chordscribe.llm.prompts import Prompt
from chordscribe.llm.types import LLMRequest, Tier
from chordscribe.observability.tracing import set_attributes, traced
from chordscribe.pipeline.models import (
    ChordSegment,
    ChordSequence,
    Correction,
    KeyEstimate,
)
from chordscribe.theory import Chord, key_tonic_name, name_to_pc, normalize_label
from chordscribe.theory.roman import roman_numeral

log = logging.getLogger("chordscribe.agent")

# Structured output schema for the final answer (strict subset of JSON Schema).
_DECISION = {
    "type": "object",
    "properties": {
        "segment_id": {"type": "integer"},
        "action": {"type": "string", "enum": ["keep", "replace"]},
        "label": {"type": "string"},
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": ["segment_id", "action", "label", "confidence", "rationale"],
    "additionalProperties": False,
}
REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decisions": {"type": "array", "items": _DECISION},
        "key": {
            "type": "object",
            "properties": {k: v for k, v in _DECISION["properties"].items()  # type: ignore[attr-defined]
                           if k != "segment_id"},
            "required": ["action", "label", "confidence", "rationale"],
            "additionalProperties": False,
        },
        "overall_confidence": {"type": "number"},
    },
    "required": ["decisions", "key", "overall_confidence"],
    "additionalProperties": False,
}


class ReviewDecision(BaseModel):
    segment_id: int
    action: Literal["keep", "replace"]
    label: str
    confidence: float
    rationale: str


class KeyDecision(BaseModel):
    action: Literal["keep", "replace"]
    label: str
    confidence: float
    rationale: str


class ReviewOutput(BaseModel):
    decisions: list[ReviewDecision]
    key: KeyDecision
    overall_confidence: float


@dataclass
class Flagged:
    id: int
    start: float
    end: float
    label: str
    confidence: float
    candidates: list[tuple[str, float]]       # (label, acoustic score), current first
    reason: str


# --------------------------------------------------------------------------- flagging
def flag_segments(chords: ChordSequence, cfg: AgentConfig) -> list[Flagged]:
    """Which segments the agent reviews (deterministic, capped, lowest confidence first)."""
    segs = chords.segments
    flagged: list[Flagged] = []
    for i, s in enumerate(segs):
        top_alt = s.alternatives[0].score if s.alternatives else 0.0
        if s.label == "N":
            interior = 0 < i < len(segs) - 1
            if interior and s.end - s.start >= cfg.long_no_chord_s and s.alternatives:
                reason = "long_no_chord"
            else:
                continue
        elif s.confidence < cfg.review_threshold:
            reason = "low_confidence"
        elif s.alternatives and s.confidence - top_alt <= cfg.alternative_margin:
            reason = "close_alternative"
        else:
            continue
        cands = [(s.label, s.confidence)] + [(a.label, a.score) for a in s.alternatives
                                             if a.label != s.label]
        flagged.append(Flagged(i, s.start, s.end, s.label, s.confidence, cands, reason))
    flagged.sort(key=lambda f: f.confidence)
    return sorted(flagged[:cfg.max_segments], key=lambda f: f.id)


def flag_key(key: KeyEstimate, cfg: AgentConfig) -> list[tuple[str, float]] | None:
    """Key candidates for review: the estimate, its relative key, and any key scoring within
    0.1. The relative key is *always* included: major and relative minor share their pitch
    content, so a profile-correlation margin says nothing about that choice (F-4)."""
    if not cfg.review_key or not key.scores:
        return None
    rel_mode = "minor" if key.mode == "major" else "major"
    rel_pc = (key.tonic_pc + (9 if key.mode == "major" else 3)) % 12
    relative = f"{key_tonic_name(rel_pc, rel_mode)} {rel_mode}"  # type: ignore[arg-type]
    best = max(key.scores.values())
    cands = [(key.label, key.scores.get(key.label, best)),
             (relative, key.scores.get(relative, 0.0))]
    cands += [(k, v) for k, v in sorted(key.scores.items(), key=lambda kv: -kv[1])
              if v >= best - 0.1 and k not in (key.label, relative)][:2]
    return cands


# --------------------------------------------------------------------------- prompt material
def chord_sheet(chords: ChordSequence, key: KeyEstimate) -> str:
    rows = ["id | start | end | label | roman | conf | alts"]
    for i, s in enumerate(chords.segments):
        roman = roman_numeral(Chord.parse(s.label), key.tonic_pc, key.mode)
        alts = ", ".join(f"{a.label} {a.score:.2f}" for a in s.alternatives)
        rows.append(f"{i} | {s.start:.2f} | {s.end:.2f} | {s.label} | {roman} | "
                    f"{s.confidence:.2f} | {alts}")
    return "\n".join(rows)


def task_json(flagged: list[Flagged], key_cands: list[tuple[str, float]] | None,
              chords: ChordSequence, key: KeyEstimate) -> str:
    return json.dumps({
        "key": {"current": key.label, "flagged": key_cands is not None,
                "candidates": [{"label": k, "score": round(v, 3)} for k, v in key_cands or []]},
        "segments": [{"segment_id": f.id, "start": f.start, "end": f.end, "current": f.label,
                      "reason": f.reason,
                      "candidates": [{"label": lab, "score": round(sc, 3)}
                                     for lab, sc in f.candidates]} for f in flagged],
        "context": [s.label for s in chords.segments],
    }, indent=1)


# --------------------------------------------------------------------------- agent loop
@dataclass
class AgentRun:
    output: ReviewOutput | None
    tier: Tier
    served_model: str
    refused: bool = False
    error: str | None = None
    tool_log: list[str] = field(default_factory=list)
    steps: int = 0


def _run_result(run: AgentRun, span: Span) -> None:
    set_attributes(span, {"chordscribe.agent.steps": run.steps,
                          "chordscribe.agent.refused": run.refused,
                          "chordscribe.agent.error": run.error,
                          "chordscribe.agent.served_model": run.served_model,
                          "chordscribe.agent.tool_calls": len(run.tool_log)})


@traced(lambda gateway, prompt, user_text, tools, tier, max_steps: f"agent.conversation {tier}",
        attributes=lambda gateway, prompt, user_text, tools, tier, max_steps: {
            "chordscribe.agent.tier": tier, "chordscribe.prompt.ref": prompt.ref},
        on_result=_run_result)
def run_conversation(gateway: Gateway, prompt: Prompt, user_text: str, tools: ToolContext,
                     tier: Tier, max_steps: int) -> AgentRun:
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_text}]
    system = prompt.render_system()
    served = ""
    for step in range(max_steps):
        resp = gateway.complete(LLMRequest(
            purpose="chord_review", system=system, messages=messages, tools=TOOL_DEFS,
            output_schema=REVIEW_SCHEMA, prompt_ref=prompt.ref), tier)
        served = resp.model
        if resp.stop_reason == "refusal":
            return AgentRun(None, tier, served, refused=True, tool_log=list(tools.log),
                            steps=step + 1)
        if resp.tool_calls:
            messages.append({"role": "assistant", "content": resp.assistant_content})
            results = []
            for call in resp.tool_calls:                  # all results in ONE user message
                content, is_error = tools.execute(call.name, call.input, call.id)
                results.append({"type": "tool_result", "tool_use_id": call.id,
                                "content": content, "is_error": is_error})
            messages.append({"role": "user", "content": results})
            continue
        if resp.stop_reason == "max_tokens":
            return AgentRun(None, tier, served, error="max_tokens", tool_log=list(tools.log),
                            steps=step + 1)
        try:
            return AgentRun(ReviewOutput.model_validate_json(resp.text), tier, served,
                            tool_log=list(tools.log), steps=step + 1)
        except ValidationError as e:
            return AgentRun(None, tier, served, error=f"invalid output: {e.error_count()} "
                            "errors", tool_log=list(tools.log), steps=step + 1)
    return AgentRun(None, tier, served, error="step limit", tool_log=list(tools.log),
                    steps=max_steps)


def _review_result(result: tuple[AgentRun, bool], span: Span) -> None:
    run, escalated = result
    set_attributes(span, {"chordscribe.agent.escalated": escalated,
                          "chordscribe.agent.tier": run.tier,
                          "chordscribe.agent.outcome": "ok" if run.output else (
                              run.error or "refusal")})


@traced("agent.review",
        attributes=lambda gateway, prompt, tools, cfg, flagged, key_cands, chords, key: {
            "chordscribe.agent.routing": cfg.routing, "chordscribe.agent.flagged": len(flagged),
            "chordscribe.agent.key_flagged": key_cands is not None},
        on_result=_review_result)
def review(gateway: Gateway, prompt: Prompt, tools: ToolContext, cfg: AgentConfig,
           flagged: list[Flagged], key_cands: list[tuple[str, float]] | None,
           chords: ChordSequence, key: KeyEstimate) -> tuple[AgentRun, bool]:
    """Cascade (cheap -> strong) or single tier. Returns (run used, escalated)."""
    user_text = prompt.render_user(key=key.label, sheet=chord_sheet(chords, key),
                                   task_json=task_json(flagged, key_cands, chords, key))
    tiers: list[Tier] = ["cheap", "strong"] if cfg.routing == "cascade" else [cfg.routing]
    run: AgentRun | None = None
    for i, tier in enumerate(tiers):
        run = run_conversation(gateway, prompt, user_text, tools, tier, cfg.max_steps)
        last = i == len(tiers) - 1
        good = run.output is not None and not run.refused
        if good and (last or run.output.overall_confidence >= cfg.escalate_below):  # type: ignore[union-attr]
            return run, i > 0
        if not last:
            why = run.error or ("refusal" if run.refused else
                                f"confidence {run.output.overall_confidence:.2f}"  # type: ignore[union-attr]
                                if run.output else "no output")
            log.info("Escalating review from %s to %s (%s)", tier, tiers[i + 1], why)
    assert run is not None
    return run, len(tiers) > 1


# --------------------------------------------------------------------------- apply
def _norm(label: str) -> str:
    try:
        return normalize_label(label)
    except ValueError:
        return f"<invalid:{label}>"


def apply_decisions(chords: ChordSequence, key: KeyEstimate, flagged: list[Flagged],
                    key_cands: list[tuple[str, float]] | None, run: AgentRun,
                    prompt_ref: str) -> tuple[ChordSequence, KeyEstimate, list[Correction]]:
    """Validate every decision against its candidates; apply the valid replacements."""
    assert run.output is not None
    by_id = {f.id: f for f in flagged}
    labels = [s.label for s in chords.segments]
    corrections: list[Correction] = []
    seen: set[int] = set()
    for d in run.output.decisions:
        f = by_id.get(d.segment_id)
        allowed = [_norm(c[0]) for c in f.candidates] if f else []
        after = _norm(d.label) if d.action == "replace" else (f.label if f else d.label)
        reject = None
        if f is None:
            reject = "segment was not flagged"
        elif d.segment_id in seen:
            reject = "duplicate decision"
        elif d.action == "replace" and after not in allowed:
            reject = f"label {d.label!r} is not an acoustic candidate"
        applied = reject is None and d.action == "replace" and f is not None \
            and after != _norm(f.label)
        if applied and f is not None:
            labels[f.id] = after
        seen.add(d.segment_id)
        corrections.append(Correction(
            kind="chord", segment_id=d.segment_id, start=f.start if f else None,
            end=f.end if f else None, before=f.label if f else "?", after=after,
            candidates=allowed, acoustic_confidence=f.confidence if f else None,
            llm_confidence=d.confidence, rationale=d.rationale, applied=applied,
            reject_reason=reject, model=run.served_model, prompt=prompt_ref,
            tool_calls=run.tool_log))

    new_key = key
    kd = run.output.key
    if key_cands is not None:
        allowed_keys = [k for k, _ in key_cands]
        reject = None if kd.action == "keep" or kd.label in allowed_keys else \
            f"key {kd.label!r} is not a candidate"
        applied = kd.action == "replace" and reject is None and kd.label != key.label
        if applied:
            tonic, mode = kd.label.split(" ")
            new_key = key.model_copy(update={"tonic": tonic, "tonic_pc": name_to_pc(tonic),
                                             "mode": mode, "confidence": kd.confidence})
        corrections.append(Correction(
            kind="key", before=key.label, after=kd.label if kd.action == "replace" else key.label,
            candidates=allowed_keys, llm_confidence=kd.confidence, rationale=kd.rationale,
            applied=applied, reject_reason=reject, model=run.served_model, prompt=prompt_ref,
            tool_calls=run.tool_log))

    merged: list[ChordSegment] = []
    for seg, lab in zip(chords.segments, labels, strict=True):
        s = seg.model_copy(update={"label": lab})
        if merged and merged[-1].label == lab:
            merged[-1] = merged[-1].model_copy(update={"end": s.end})
        else:
            merged.append(s)
    return chords.model_copy(update={"segments": merged}), new_key, corrections
