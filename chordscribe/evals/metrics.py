"""Per-item metrics (ADR-026), all computed with mir_eval inside an evaluation window.

Every metric is in [0, 1], higher is better, or ``None`` when it does not apply (e.g. no
reference chords comparable under a vocabulary, no melody reference). ``None`` is excluded
from averages — mir_eval itself would return 0 there, which silently drags means down.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence

import mir_eval
import numpy as np

from chordscribe.pipeline.models import AnalysisResult, Note
from chordscribe.theory import midi_to_hz

Metrics = dict[str, float | None]

# name -> mir_eval comparison function
CHORD_VOCABS: dict[str, Callable[..., np.ndarray]] = {
    "chord_root": mir_eval.chord.root,
    "chord_majmin": mir_eval.chord.majmin,
    "chord_majmin_inv": mir_eval.chord.majmin_inv,
    "chord_sevenths": mir_eval.chord.sevenths,
    "chord_sevenths_inv": mir_eval.chord.sevenths_inv,
}
BEAT_TOLERANCE_S = 0.07         # MIREX beat F-measure window
ONSET_TOLERANCE_S = 0.05        # MIREX note onset tolerance
OFFSET_RATIO = 0.2              # MIREX note offset tolerance (20% of note duration)

ALL_METRICS = [*CHORD_VOCABS, "chord_segmentation", "key_weighted", "key_exact", "beat_f",
               "downbeat_f", "melody_onset_f1", "melody_onset_offset_f1"]


def _clip(segments: Sequence[tuple[float, float, str]], end: float
          ) -> list[tuple[float, float, str]]:
    return [(s, min(e, end), lab) for s, e, lab in segments if s < end and min(e, end) > s]


def chord_metrics(ref: Sequence[tuple[float, float, str]],
                  est: Sequence[tuple[float, float, str]], window_end: float) -> Metrics:
    ref = _clip(ref, window_end)
    est = _clip(est, window_end)
    out: Metrics = dict.fromkeys([*CHORD_VOCABS, "chord_segmentation"])
    if not ref or not est:
        return out
    ref_i = np.array([[s, e] for s, e, _ in ref])
    est_i = np.array([[s, e] for s, e, _ in est])
    ref_l = [lab for *_, lab in ref]
    est_l = [lab for *_, lab in est]
    t0, t1 = float(ref_i.min()), float(ref_i.max())
    ref_i, ref_l = mir_eval.util.adjust_intervals(ref_i, ref_l, t0, t1, "N", "N")
    est_i, est_l = mir_eval.util.adjust_intervals(est_i, est_l, t0, t1, "N", "N")
    merged, r_l, e_l = mir_eval.util.merge_labeled_intervals(ref_i, ref_l, est_i, est_l)
    durations = mir_eval.util.intervals_to_durations(merged)
    for name, compare in CHORD_VOCABS.items():
        comps = np.asarray(compare(r_l, e_l), dtype=float)
        valid = comps >= 0
        if durations[valid].sum() <= 0:
            continue                                   # nothing comparable: not applicable
        out[name] = float(mir_eval.chord.weighted_accuracy(comps, durations))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["chord_segmentation"] = float(mir_eval.chord.seg(ref_i, est_i))
    return out


def key_metrics(ref_tonic: str, ref_mode: str, est_tonic: str, est_mode: str) -> Metrics:
    ref = f"{ref_tonic} {ref_mode}"
    est = f"{est_tonic} {est_mode}"
    weighted = float(mir_eval.key.weighted_score(ref, est))   # MIREX: fifth .5, relative .3...
    return {"key_weighted": weighted, "key_exact": float(weighted == 1.0)}


def beat_metrics(ref_beats: Sequence[float], ref_pos: Sequence[int], est_beats: Sequence[float],
                 est_downbeats: Sequence[float], window_end: float) -> Metrics:
    def f(ref: np.ndarray, est: np.ndarray) -> float | None:
        ref = mir_eval.beat.trim_beats(ref[ref < window_end])   # MIREX: ignore first 5 s
        est = mir_eval.beat.trim_beats(est[est < window_end])
        if len(ref) == 0:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(mir_eval.beat.f_measure(ref, est, BEAT_TOLERANCE_S))

    ref_b = np.asarray(ref_beats, dtype=float)
    ref_d = ref_b[np.asarray(ref_pos) == 1] if len(ref_pos) else np.array([])
    return {"beat_f": f(ref_b, np.asarray(est_beats, dtype=float)),
            "downbeat_f": f(ref_d, np.asarray(est_downbeats, dtype=float))}


def melody_metrics(ref: Sequence[Note] | None, est: Sequence[Note], window_end: float) -> Metrics:
    none: Metrics = {"melody_onset_f1": None, "melody_onset_offset_f1": None}
    if ref is None:
        return none
    ref = [n for n in ref if n.start < window_end]
    if not ref:
        return none
    est = [n for n in est if n.start < window_end]
    if not est:
        return {"melody_onset_f1": 0.0, "melody_onset_offset_f1": 0.0}

    def arrays(notes: Sequence[Note]) -> tuple[np.ndarray, np.ndarray]:
        iv = np.array([[n.start, max(n.end, n.start + 1e-3)] for n in notes])
        return iv, np.array([midi_to_hz(n.pitch) for n in notes])

    ri, rp = arrays(ref)
    ei, ep = arrays(est)
    _, _, f_on, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ri, rp, ei, ep, onset_tolerance=ONSET_TOLERANCE_S, offset_ratio=None)
    _, _, f_onoff, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ri, rp, ei, ep, onset_tolerance=ONSET_TOLERANCE_S, offset_ratio=OFFSET_RATIO)
    return {"melody_onset_f1": float(f_on), "melody_onset_offset_f1": float(f_onoff)}


def oracle_majmin(result: AnalysisResult, ref: Sequence[tuple[float, float, str]],
                  window_end: float) -> float | None:
    """Upper bound of label-only correction: majmin if every flagged segment got the
    candidate that best matches the reference. Headroom = oracle - raw."""
    if result.review is None:
        return None
    segs = [(s.start, s.end, s.label) for s in result.review.raw_chords.segments]
    for idx, cands in result.review.candidates.items():
        if idx >= len(segs):
            continue
        s, e, _ = segs[idx]
        best = max(cands, key=lambda lab: chord_metrics(
            [r for r in ref if r[0] < e and r[1] > s], [(s, e, lab)], window_end)
            ["chord_majmin"] or 0.0)
        segs[idx] = (s, e, best)
    return chord_metrics(ref, segs, window_end)["chord_majmin"]


def correction_outcomes(result: AnalysisResult, ref: Sequence[tuple[float, float, str]],
                        ref_key: tuple[str, str], window_end: float) -> dict[str, float | None]:
    """Judge each *applied* correction against the reference (ADR-036): fixed (wrong ->
    right), broke (right -> wrong), neutral (both right or both wrong). majmin equivalence."""
    if result.review is None:
        return {}
    fixed = broke = neutral = 0
    for c in result.review.corrections:
        if not c.applied:
            continue
        if c.kind == "key":
            truth = f"{ref_key[0]} {ref_key[1]}"
            before_ok, after_ok = c.before == truth, c.after == truth
        else:
            if c.start is None or c.end is None or c.start >= window_end:
                continue
            mid = (c.start + min(c.end, window_end)) / 2
            label = next((lab for s, e, lab in ref if s <= mid < e), None)
            if label is None:
                continue
            comps = mir_eval.chord.majmin([label, label], [c.before, c.after])
            if comps[0] < 0:                       # reference not comparable under majmin
                continue
            before_ok, after_ok = comps[0] == 1, comps[1] == 1
        if after_ok and not before_ok:
            fixed += 1
        elif before_ok and not after_ok:
            broke += 1
        else:
            neutral += 1
    u = result.review.usage
    oracle = oracle_majmin(result, ref, window_end)
    return {"chord_majmin_raw": chord_metrics(
                ref, [(s.start, s.end, s.label) for s in result.review.raw_chords.segments],
                window_end)["chord_majmin"],
            "chord_majmin_oracle": oracle,"corrections_applied": float(fixed + broke + neutral),
            "corrections_fixed": float(fixed), "corrections_broke": float(broke),
            "llm_calls": float(u.calls), "llm_cost_usd": u.cost_usd,
            "escalated": float(result.review.escalated)}


def score_item(result: AnalysisResult, ref_chords: Sequence[tuple[float, float, str]],
               ref_key: tuple[str, str], ref_beats: Sequence[float], ref_positions: Sequence[int],
               ref_melody: Sequence[Note] | None, window_end: float) -> Metrics:
    est_chords = [(s.start, s.end, s.label) for s in result.chords.segments]
    return (chord_metrics(ref_chords, est_chords, window_end)
            | key_metrics(*ref_key, result.key.tonic, result.key.mode)
            | beat_metrics(ref_beats, ref_positions, result.beats.beats, result.beats.downbeats,
                           window_end)
            | melody_metrics(ref_melody, result.melody.notes, window_end))
