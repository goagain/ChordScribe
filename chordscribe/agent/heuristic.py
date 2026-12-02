"""Rule-based "provider" speaking the gateway protocol (ADR-033/038).

It reads the same task the LLM gets and applies a fixed music-theory prior: prefer
candidates diatonic to the key, prefer keys whose tonic chord opens or closes the song.
Two roles: run the whole agent path offline, and serve as the ablation baseline an LLM
must beat to justify its cost.
"""

from __future__ import annotations

import json
import re
from typing import Any

from chordscribe.llm.types import LLMRequest, ProviderResponse
from chordscribe.theory import Chord, name_to_pc
from chordscribe.theory.roman import is_diatonic

MODEL = "heuristic-v2"  # v2: judge chords in the key it decides, not the raw key
DIATONIC_BONUS = 0.25
REPLACE_MARGIN = 0.05
_TASK = re.compile(r"<task>\s*(.*?)\s*</task>", re.DOTALL)
_ANALYSIS = re.compile(r"<analysis>\s*(.*?)\s*</analysis>", re.DOTALL)


def _last_user_text(request: LLMRequest) -> str:
    for m in reversed(request.messages):
        if m["role"] == "user" and isinstance(m["content"], str):
            return m["content"]
    raise ValueError("no user text in request")


def _key_parts(label: str) -> tuple[int, str]:
    tonic, mode = label.split(" ")
    return name_to_pc(tonic), mode


def _decide_chords(task: dict[str, Any], key_label: str) -> list[dict[str, Any]]:
    """Diatonic prior relative to ``key_label`` — the key decided in this same review.
    (v1 used the raw key while also replacing it: in C#m it "fixed" correct D chords that
    are diatonic in the F#m it switched to — precision 0.17 on the MuseScore render.)"""
    tonic, mode = _key_parts(key_label)
    out = []
    for seg in task["segments"]:
        scored = []
        for c in seg["candidates"]:
            chord = Chord.parse(c["label"])
            bonus = DIATONIC_BONUS if not chord.is_no_chord and is_diatonic(
                chord, tonic, mode) else 0.0  # type: ignore[arg-type]
            scored.append((c["score"] + bonus, c["label"]))
        current_score = next(s for s, lab in scored if lab == seg["current"])
        best_score, best = max(scored)
        replace = best != seg["current"] and best_score - current_score > REPLACE_MARGIN
        out.append({"segment_id": seg["segment_id"],
                    "action": "replace" if replace else "keep",
                    "label": best if replace else seg["current"],
                    "confidence": round(min(0.95, 0.5 + best_score - current_score), 3),
                    "rationale": ("diatonic candidate preferred" if replace
                                  else "current label already fits the key")})
    return out


def _decide_key(task: dict[str, Any]) -> dict[str, Any]:
    current = task["key"]["current"]
    if not task["key"]["flagged"]:
        return {"action": "keep", "label": current, "confidence": 0.9,
                "rationale": "key not flagged"}
    context = [Chord.parse(lab) for lab in task["context"] if lab != "N"]
    best_label, best_score = current, -1e9
    for cand in task["key"]["candidates"]:
        tonic, mode = _key_parts(cand["label"])
        score = cand["score"]
        for edge in (context[:1], context[-1:]):
            for c in edge:
                is_minor = c.quality.startswith("min")
                if c.root == tonic and is_minor == (mode == "minor"):
                    score += 0.1
        if context:
            score += 0.1 * sum(is_diatonic(c, tonic, mode) for c in context) / len(context)  # type: ignore[arg-type]
        if score > best_score:
            best_label, best_score = cand["label"], score
    action = "replace" if best_label != current else "keep"
    return {"action": action, "label": best_label, "confidence": 0.7,
            "rationale": "tonic chord at the start/end and diatonic coverage"}


def _explain(analysis: dict[str, Any]) -> str:
    patterns = ", ".join(p["digits"] for p in analysis.get("patterns", [])) or "none"
    colour = [c["label"] for c in analysis.get("chords", []) if c.get("function")]
    return (f"The song is in {analysis['key']}. Recognised progressions: {patterns}. "
            f"Chords outside the key: {', '.join(colour) or 'none'}. "
            "(Template explanation from the heuristic provider — enable an LLM provider "
            "for a written analysis.)")


class HeuristicProvider:
    name = "heuristic"

    def complete(self, request: LLMRequest, model: str, effort: str | None) -> ProviderResponse:
        text = _last_user_text(request)
        if request.purpose == "chord_review":
            m = _TASK.search(text)
            if m is None:
                raise ValueError("review request without a <task> block")
            task = json.loads(m.group(1))
            key = _decide_key(task)                   # key first, chords in that key
            body = json.dumps({"decisions": _decide_chords(task, key["label"]), "key": key,
                               "overall_confidence": 0.8})
        elif request.purpose == "explain_harmony":
            m = _ANALYSIS.search(text)
            body = _explain(json.loads(m.group(1)) if m else {"key": "?"})
        else:
            raise ValueError(f"heuristic provider can't handle {request.purpose!r}")
        return ProviderResponse(model=MODEL, text=body, tool_calls=[], stop_reason="end_turn",
                                assistant_content=[{"type": "text", "text": body}])
