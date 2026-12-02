"""Phase 4: Roman numerals, harmonic analysis, review flagging, agent loop, validation,
heuristic baseline, review stage end to end, correction evaluation."""

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from chordscribe.agent.heuristic import HeuristicProvider
from chordscribe.agent.review import (
    AgentRun,
    Flagged,
    KeyDecision,
    ReviewDecision,
    ReviewOutput,
    apply_decisions,
    flag_key,
    flag_segments,
    run_conversation,
)
from chordscribe.agent.stages import ReviewStage
from chordscribe.agent.tools import ToolContext
from chordscribe.analysis.harmony import analyze
from chordscribe.config import AgentConfig, ChordConfig, LLMConfig, LLMTierConfig
from chordscribe.llm.gateway import Gateway
from chordscribe.llm.prompts import load_prompt
from chordscribe.llm.providers.scripted import ScriptedProvider, text_response, tool_response
from chordscribe.pipeline.base import StageContext, Storage
from chordscribe.pipeline.models import (
    BeatGrid,
    ChordAlternative,
    ChordSegment,
    ChordSequence,
    KeyEstimate,
    ReviewInput,
    TimeSignature,
)
from chordscribe.theory import Chord
from chordscribe.theory.roman import roman_numeral, scale_digit


def _key(tonic: str = "C", pc: int = 0, mode: str = "major", scores: dict | None = None
         ) -> KeyEstimate:
    return KeyEstimate(tonic=tonic, tonic_pc=pc, mode=mode, confidence=0.9,  # type: ignore[arg-type]
                       scores=scores or {"C major": 0.9, "A minor": 0.7, "G major": 0.5})


def _seq(items: list[tuple[str, float, list[tuple[str, float]]]], dur: float = 2.0
         ) -> ChordSequence:
    return ChordSequence(backend="t", vocabulary="majmin", segments=[
        ChordSegment(start=i * dur, end=(i + 1) * dur, label=lab, confidence=conf,
                     alternatives=[ChordAlternative(label=a, score=s) for a, s in alts])
        for i, (lab, conf, alts) in enumerate(items)])


# ---------------------------------------------------------------- theory + analysis
@pytest.mark.parametrize("label,roman", [
    ("C", "I"), ("A:min", "vi"), ("G:7", "V7"), ("G:7/3", "V65"), ("G:7/5", "V43"),
    ("G:7/b7", "V42"), ("C/3", "I6"), ("C/5", "I64"), ("Bb", "bVII"), ("F:min", "iv"),
    ("B:dim", "vii°"), ("B:hdim7", "viiø7"), ("D:min7", "ii7"), ("F#:dim", "#iv°"),
])
def test_roman_numerals_in_c_major(label: str, roman: str) -> None:
    assert roman_numeral(Chord.parse(label), 0, "major") == roman


def test_minor_key_numerals_and_jianpu_digits() -> None:
    am = [roman_numeral(Chord.parse(lab), 9, "minor") for lab in ["A:min", "F", "C", "G", "E"]]
    assert am == ["i", "VI", "III", "VII", "V"]
    # C-pop convention: minor keys numbered from the relative major -> Am F C G = 6 4 1 5
    assert [scale_digit(Chord.parse(lab), 9, "minor") for lab in ["A:min", "F", "C", "G"]] \
        == ["6", "4", "1", "5"]


def test_analysis_patterns_borrowed_and_secondary_dominants() -> None:
    labels = ["F", "G", "E:min", "A:min", "D:min", "G", "C", "E:7", "A:min", "Bb", "C"]
    report = analyze(_seq([(lab, 1.0, []) for lab in labels]), _key())
    assert [p.digits for p in report.patterns] == ["4536251"]
    assert report.chords[7].function == "V/vi"
    assert report.chords[9].function == "borrowed"
    assert report.borrowed == [9] and report.secondary_dominants == [7]


def test_analysis_detects_a_sustained_modulation() -> None:
    first = ["C", "F", "G", "C"] * 3                  # C major
    second = ["D", "G", "A", "D"] * 3                 # D major
    report = analyze(_seq([(lab, 1.0, []) for lab in first + second], dur=1.5), _key())
    assert report.modulations and report.modulations[0].key == "D major"
    assert report.modulations[0].start >= 12.0


# ---------------------------------------------------------------- flagging
def test_flag_segments_rules() -> None:
    seq = _seq([("C", 0.9, [("A:min", 0.05)]),        # confident -> not flagged
                ("G", 0.4, [("E:min", 0.3)]),         # low confidence
                ("A:min", 0.7, [("C", 0.65)]),        # close alternative
                ("N", 0.9, [("F", 0.05)]),            # interior N, short -> not flagged
                ("C", 0.9, [])])
    flagged = flag_segments(seq, AgentConfig())
    assert [(f.id, f.reason) for f in flagged] == [(1, "low_confidence"),
                                                   (2, "close_alternative")]
    assert flagged[0].candidates[0] == ("G", 0.4)     # current label is always a candidate
    long_n = _seq([("C", 0.9, []), ("N", 0.9, [("F", 0.05)]), ("C", 0.9, [])], dur=4.0)
    assert flag_segments(long_n, AgentConfig())[0].reason == "long_no_chord"


def test_flag_key_always_includes_relative_key() -> None:
    cands = flag_key(_key(scores={"C major": 0.95, "G major": 0.6, "A minor": 0.5}),
                     AgentConfig())
    assert cands is not None and [c[0] for c in cands][:2] == ["C major", "A minor"]
    assert flag_key(_key(), AgentConfig(review_key=False)) is None


# ---------------------------------------------------------------- validation + apply
def _flagged() -> list[Flagged]:
    return [Flagged(1, 2.0, 4.0, "G", 0.4, [("G", 0.4), ("E:min", 0.3)], "low_confidence")]


def test_apply_decisions_validates_against_candidates() -> None:
    seq = _seq([("C", 0.9, []), ("G", 0.4, [("E:min", 0.3)]), ("E:min", 0.9, [])])
    out = ReviewOutput(decisions=[
        ReviewDecision(segment_id=1, action="replace", label="E:min", confidence=0.8,
                       rationale="bass E"),
        ReviewDecision(segment_id=2, action="replace", label="C", confidence=0.9,
                       rationale="not flagged"),
    ], key=KeyDecision(action="replace", label="A minor", confidence=0.7, rationale="ends on Am"),
        overall_confidence=0.8)
    run = AgentRun(out, "cheap", "m", tool_log=["segment_profile({...})"])
    chords, key, corr = apply_decisions(seq, _key(), _flagged(),
                                        [("C major", 0.9), ("A minor", 0.7)], run, "p@v1")
    assert [s.label for s in chords.segments] == ["C", "E:min"]      # merged with neighbour
    assert chords.segments[1].start == 2.0 and chords.segments[1].end == 6.0
    assert key.label == "A minor" and key.tonic_pc == 9
    applied = [c for c in corr if c.applied]
    assert {(c.kind, c.before, c.after) for c in applied} == {("chord", "G", "E:min"),
                                                              ("key", "C major", "A minor")}
    rejected = [c for c in corr if c.reject_reason]
    assert rejected and rejected[0].segment_id == 2
    assert applied[0].tool_calls == ["segment_profile({...})"]


def test_hallucinated_label_is_rejected() -> None:
    seq = _seq([("C", 0.9, []), ("G", 0.4, [("E:min", 0.3)])])
    out = ReviewOutput(decisions=[ReviewDecision(segment_id=1, action="replace",
                                                 label="F#:maj7", confidence=0.99,
                                                 rationale="trust me")],
                       key=KeyDecision(action="keep", label="C major", confidence=1,
                                       rationale="-"), overall_confidence=0.9)
    chords, _, corr = apply_decisions(seq, _key(), _flagged(), None, AgentRun(out, "cheap", "m"),
                                      "p")
    assert [s.label for s in chords.segments] == ["C", "G"]
    assert "not an acoustic candidate" in (corr[0].reject_reason or "")


# ---------------------------------------------------------------- agent loop
def _ctx(tmp_path: Path, seq: ChordSequence) -> ToolContext:
    from tests.conftest import wav_ref

    storage = Storage(tmp_path / "cache")
    t = np.arange(22050 * 8) / 22050
    y = sum(np.sin(2 * np.pi * f * t) for f in (261.6, 329.6, 392.0)).astype(np.float32) * 0.2
    ref = wav_ref(storage, "c_major.wav", y, 22050)
    beats = BeatGrid(beats=[i * 0.5 for i in range(16)],
                     beat_positions=[i % 4 + 1 for i in range(16)], tempo_bpm=120,
                     time_signature=TimeSignature(), confidence=1, backend="t")
    return ToolContext(storage=storage, inp=ReviewInput(chords=seq, key=_key(), beats=beats,
                                                        audio=[ref], is_mixture=False),
                       chord_config=ChordConfig())


def _gateway(provider: ScriptedProvider) -> Gateway:
    cfg = LLMConfig(provider="scripted", cheap=LLMTierConfig(models=["m-cheap"]),
                    strong=LLMTierConfig(models=["m-strong"]))
    return Gateway(cfg, provider)


def _final(seg_label: str = "E:min", conf: float = 0.9) -> dict:
    return {"decisions": [{"segment_id": 1, "action": "replace", "label": seg_label,
                           "confidence": conf, "rationale": "r"}],
            "key": {"action": "keep", "label": "C major", "confidence": 0.9, "rationale": "r"},
            "overall_confidence": conf}


def test_conversation_runs_tools_and_returns_all_results_in_one_message(tmp_path: Path) -> None:
    seq = _seq([("C", 0.9, []), ("G", 0.4, [("E:min", 0.3)])], dur=4.0)
    prov = ScriptedProvider([
        tool_response([("segment_profile", {"start": 0.0, "end": 4.0}),
                       ("key_scores", {}), ("no_such_tool", {})]),
        text_response(_final())])
    tools = _ctx(tmp_path, seq)
    run = run_conversation(_gateway(prov), load_prompt("review_chords"), "task", tools,
                           "cheap", max_steps=4)
    assert run.output is not None and run.output.decisions[0].label == "E:min"
    second_request = prov.requests[1][1]
    results = second_request.messages[-1]["content"]
    assert [r["type"] for r in results] == ["tool_result"] * 3        # one user message
    profile = json.loads(results[0]["content"])
    assert {p["note"] for p in profile["pitch_classes"][:3]} == {"C", "E", "G"}
    assert results[2]["is_error"] is True                              # unknown tool
    assert len(run.tool_log) == 3


def test_invalid_output_and_step_limit(tmp_path: Path) -> None:
    seq = _seq([("C", 0.9, []), ("G", 0.4, [("E:min", 0.3)])], dur=4.0)
    prompt = load_prompt("review_chords")
    bad = run_conversation(_gateway(ScriptedProvider([text_response("not json")])), prompt,
                           "t", _ctx(tmp_path, seq), "cheap", 4)
    assert bad.output is None and "invalid output" in (bad.error or "")
    loop = ScriptedProvider([tool_response([("key_scores", {})])] * 2)
    limited = run_conversation(_gateway(loop), prompt, "t", _ctx(tmp_path, seq), "cheap", 2)
    assert limited.error == "step limit"


def _stage_input(tmp_path: Path) -> tuple[ReviewInput, StageContext]:
    seq = _seq([("C", 0.9, []), ("G", 0.4, [("E:min", 0.3)]), ("C", 0.9, [])], dur=2.0)
    tools = _ctx(tmp_path, seq)
    ctx = StageContext(storage=tools.storage, work_dir=tmp_path / "w", final_dir=tmp_path / "w",
                       device="cpu", log=logging.getLogger("t"))
    return tools.inp, ctx


def test_review_stage_cascade_escalates_on_low_confidence(tmp_path: Path) -> None:
    prov = ScriptedProvider([text_response(_final(conf=0.3), model="m-cheap"),   # unsure
                             text_response(_final(conf=0.9), model="m-strong")])
    llm = LLMConfig(provider="scripted", cheap=LLMTierConfig(models=["m-cheap"]),
                    strong=LLMTierConfig(models=["m-strong"]))
    stage = ReviewStage(AgentConfig(enabled=True, routing="cascade", llm=llm), ChordConfig(),
                        provider=prov)
    inp, ctx = _stage_input(tmp_path)
    result = stage.run(inp, ctx)
    assert result.escalated and result.tier == "strong"
    assert [m for m, _ in prov.requests] == ["m-cheap", "m-strong"]
    assert [s.label for s in result.chords.segments] == ["C", "E:min", "C"]
    assert [s.label for s in result.raw_chords.segments] == ["C", "G", "C"]
    assert result.candidates == {1: ["G", "E:min"]}
    assert result.usage.calls == 2


def test_heuristic_provider_prefers_diatonic_candidates(tmp_path: Path) -> None:
    seq = _seq([("C", 0.9, []), ("F#", 0.45, [("F", 0.42), ("D", 0.1)]), ("C", 0.9, [])])
    stage = ReviewStage(AgentConfig(enabled=True, routing="cheap"), ChordConfig(),
                        provider=HeuristicProvider())  # type: ignore[arg-type]
    inp, ctx = _stage_input(tmp_path)
    result = stage.run(inp.model_copy(update={"chords": seq}), ctx)
    assert [s.label for s in result.chords.segments][1] == "F"       # F# not diatonic in C
    assert result.usage.cost_usd == 0.0


def test_correction_outcomes_fixed_broke_and_oracle() -> None:
    from chordscribe.evals.metrics import correction_outcomes
    from chordscribe.pipeline.models import Correction, ReviewResult

    raw = _seq([("C", 0.9, []), ("G", 0.4, [("E:min", 0.3)]), ("A:min", 0.5, [("C", 0.4)])])
    final = _seq([("C", 0.9, []), ("E:min", 0.4, []), ("C", 0.5, [])])
    corr = [Correction(kind="chord", segment_id=1, start=2.0, end=4.0, before="G",
                       after="E:min", llm_confidence=0.8, rationale="", applied=True, model="m"),
            Correction(kind="chord", segment_id=2, start=4.0, end=6.0, before="A:min",
                       after="C", llm_confidence=0.8, rationale="", applied=True, model="m")]
    review = ReviewResult(chords=final, key=_key(), raw_chords=raw, raw_key=_key(),
                          corrections=corr, flagged_segments=2,
                          candidates={1: ["G", "E:min"], 2: ["A:min", "C"]})

    class R:   # minimal AnalysisResult stand-in
        pass
    r = R()
    r.review = review  # type: ignore[attr-defined]
    ref = [(0.0, 2.0, "C"), (2.0, 4.0, "E:min"), (4.0, 6.0, "A:min")]
    out = correction_outcomes(r, ref, ("C", "major"), 6.0)  # type: ignore[arg-type]
    assert out["corrections_fixed"] == 1 and out["corrections_broke"] == 1
    assert out["chord_majmin_oracle"] == pytest.approx(1.0)
    assert out["chord_majmin_raw"] == pytest.approx(2 / 3)


def test_replay_provider_writes_request_then_replays_answer(tmp_path: Path) -> None:
    """Simulation path (ADR-039): first run writes a request + tool context and stops;
    an external agent writes the answer; the second run replays it through validation."""
    from chordscribe.llm.providers.replay import ReplayProvider
    from chordscribe.pipeline.base import StageError

    sim = tmp_path / "sim"
    llm = LLMConfig(provider="replay", replay_dir=sim,
                    strong=LLMTierConfig(models=["sim-opus"]))
    stage = ReviewStage(AgentConfig(enabled=True, routing="strong", llm=llm), ChordConfig(),
                        provider=ReplayProvider(sim))
    inp, ctx = _stage_input(tmp_path)
    with pytest.raises(StageError, match="simulation pending"):
        stage.run(inp, ctx)
    req_file = next(sim.glob("*.request.json"))
    req = json.loads(req_file.read_text(encoding="utf-8"))
    assert req["model"] == "sim-opus" and "<task>" in req["user"]
    assert req["output_schema"]["required"] == ["decisions", "key", "overall_confidence"]
    assert "agent-tool" in req["tool_cli"] and next(sim.glob("*.context.json")).exists()
    assert "ANTHROPIC_API_KEY" not in str(req)       # no credential hint noise for replay

    Path(req["answer_file"]).write_text(json.dumps({
        "model": "external-agent", "text": _final(), "tool_log": ["segment_profile({...})"]}),
        encoding="utf-8")
    result = ReviewStage(AgentConfig(enabled=True, routing="strong", llm=llm), ChordConfig(),
                         provider=ReplayProvider(sim)).run(inp, ctx)
    assert [s.label for s in result.chords.segments] == ["C", "E:min", "C"]
    applied = [c for c in result.corrections if c.applied]
    assert applied[0].model == "external-agent"
    assert applied[0].tool_calls == ["segment_profile({...})"]   # external tool use attributed


def test_agent_tool_cli_runs_evidence_tools(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from chordscribe.cli import app

    inp, ctx = _stage_input(tmp_path)
    context = tmp_path / "ctx.json"
    context.write_text(json.dumps({"cache_dir": str(ctx.storage.root),
                                   "review_input": inp.model_dump(mode="json"),
                                   "chord_config": ChordConfig().model_dump()}), encoding="utf-8")
    res = CliRunner().invoke(app, ["agent-tool", str(context), "beat_grid",
                                   '{"start": 0, "end": 1.0}'])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["tempo_bpm"] == 120
    bad = CliRunner().invoke(app, ["agent-tool", str(context), "rm_rf", "{}"])
    assert bad.exit_code == 1 and "Unknown tool" in bad.output


def test_heuristic_judges_chords_in_the_key_it_decides() -> None:
    """Regression: v1 used the raw key (C#m) for the diatonic prior while switching the key
    to F#m, and replaced correct D chords (diatonic in F#m, not in C#m)."""
    from chordscribe.agent.heuristic import HeuristicProvider
    from chordscribe.llm.types import LLMRequest

    task = {"key": {"current": "C# minor", "flagged": True,
                    "candidates": [{"label": "C# minor", "score": 0.85},
                                   {"label": "F# minor", "score": 0.82}]},
            "segments": [{"segment_id": 3, "start": 6.0, "end": 8.0, "current": "D",
                          "reason": "low_confidence",
                          "candidates": [{"label": "D", "score": 0.40},
                                         {"label": "A", "score": 0.35}]}],
            "context": ["F#:min", "D", "E", "A", "D", "E", "F#:min"]}
    req = LLMRequest(purpose="chord_review", system="s",
                     messages=[{"role": "user", "content": f"<task>{json.dumps(task)}</task>"}])
    out = json.loads(HeuristicProvider().complete(req, "heuristic", None).text)
    assert out["key"]["label"] == "F# minor"                  # tonic F#m opens and closes
    assert out["decisions"][0]["action"] == "keep"            # D is diatonic in F# minor
