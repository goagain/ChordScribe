"""Build TempoMaps: score tempo, fixed BPM, beat tracking, synth+DTW (ADR-021)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import librosa
import numpy as np

from chordscribe.annotations.models import ScoreBeat, ScoreData, TempoMap
from chordscribe.synth import render_events

log = logging.getLogger("chordscribe.annotations")

ALIGN_SR = 22050
# Weight of the onset-strength row appended to chroma for DTW. Chroma alone can't see a
# re-attack of the same pitch; measured on a MuseScore render: max beat error 116 ms with
# chroma only, 49 ms at weight 1.0 (median 27 -> 16 ms); synthetic rubato unchanged (~6 ms).
# Kept at 1.0, not higher: in full mixes, onsets are dominated by drums the score lacks.
ONSET_WEIGHT = 1.0


def _first_downbeat_index(beats: Sequence[ScoreBeat]) -> int:
    """Index of bar 1 beat 1 (the first full-bar downbeat; skips a pickup)."""
    return next((i for i, b in enumerate(beats) if b.position == 1), 0)


def _with_end(beats: Sequence[ScoreBeat], times: np.ndarray, end_ql: float) -> TempoMap:
    """Anchors at every beat plus the score end (extrapolated from the last beat period)."""
    qls = [b.onset_ql for b in beats]
    secs = list(map(float, times))
    if len(qls) >= 2 and end_ql > qls[-1] + 1e-6:
        rate = (secs[-1] - secs[-2]) / (qls[-1] - qls[-2])
        qls.append(end_ql)
        secs.append(secs[-1] + (end_ql - qls[-2]) * rate)
    return TempoMap(anchors_ql=[round(q, 6) for q in qls], anchors_s=[round(s, 5) for s in secs])


# --------------------------------------------------------------------------- score / fixed
def seconds_from_marks(qls: np.ndarray, marks: Sequence[tuple[float, float]]) -> np.ndarray:
    """Integrate piecewise-constant tempo marks: (offset_ql, quarter BPM) -> seconds."""
    marks = sorted(marks) or [(0.0, 120.0)]
    starts = np.array([m[0] for m in marks])
    spq = np.array([60.0 / m[1] for m in marks])           # seconds per quarter
    seg_secs = np.diff(starts) * spq[:-1]
    t_at_start = np.concatenate([[0.0], np.cumsum(seg_secs)]) - starts[0] * spq[0]
    idx = np.clip(np.searchsorted(starts, qls, side="right") - 1, 0, len(marks) - 1)
    return t_at_start[idx] + (qls - starts[idx]) * spq[idx]


def score_tempo_map(score: ScoreData) -> TempoMap:
    qls = np.array([b.onset_ql for b in score.beats])
    return _with_end(score.beats, seconds_from_marks(qls, score.tempo_marks), score.end_ql)


def fixed_tempo_map(score: ScoreData, bpm: float, offset_s: float) -> TempoMap:
    """Metronome recording: beat i sounds at offset + (i - i0) * 60/bpm, i0 = bar 1 beat 1."""
    i0 = _first_downbeat_index(score.beats)
    times = offset_s + (np.arange(len(score.beats)) - i0) * 60.0 / bpm
    return _with_end(score.beats, times, score.end_ql)


def notated_beat_period(score: ScoreData) -> float:
    """Seconds per metrical beat at the opening tempo mark."""
    beats = score.beats
    if len(beats) < 2:
        return 0.5
    qls = np.array([beats[0].onset_ql, beats[1].onset_ql])
    t = seconds_from_marks(qls, score.tempo_marks)
    return float(t[1] - t[0])


# --------------------------------------------------------------------------- beat tracking
def correct_tempo_octave(detected: np.ndarray, expected_period: float) -> tuple[np.ndarray, str]:
    """Fix the tracker's classic double/half-tempo errors against the notated tempo."""
    if len(detected) < 3:
        return detected, "none"
    ratio = expected_period / float(np.median(np.diff(detected)))
    if 1.7 < ratio < 2.3:              # tracker found twice as many beats
        return detected, "halve"       # resolved later, once the anchor phase is known
    if 0.43 < ratio < 0.59:            # tracker found half as many beats
        mids = (detected[:-1] + detected[1:]) / 2
        return np.sort(np.concatenate([detected, mids])), "doubled"
    return detected, "none"


def beats_tempo_map(score: ScoreData, detected_beats: Sequence[float],
                    anchor_time_s: float) -> tuple[TempoMap, float, dict[str, Any]]:
    """Pair score beats one-to-one with tracked beats, anchored at bar 1 beat 1."""
    det = np.asarray(detected_beats, dtype=float)
    det, octave_fix = correct_tempo_octave(det, notated_beat_period(score))
    j0 = int(np.argmin(np.abs(det - anchor_time_s)))
    if octave_fix == "halve":
        det = det[j0 % 2::2]           # keep the phase that contains the anchor beat
        j0 = int(np.argmin(np.abs(det - anchor_time_s)))
    i0 = _first_downbeat_index(score.beats)

    qls, secs = [], []
    for i, b in enumerate(score.beats):
        j = j0 + (i - i0)
        if 0 <= j < len(det):
            qls.append(b.onset_ql)
            secs.append(det[j])
    if len(qls) < 2:
        raise ValueError("Too few tracked beats overlap the score; check --offset")
    matched = len(qls) / len(score.beats)
    # Score beats outside the tracked range are extrapolated by TempoMap.to_seconds.
    tm = TempoMap(anchors_ql=[round(q, 6) for q in qls], anchors_s=[round(s, 5) for s in secs])
    params = {"tempo_octave_fix": octave_fix, "anchor_time_s": round(anchor_time_s, 4),
              "detected_beats": int(len(det))}
    return tm, round(matched, 4), params


def first_onset_time(y: np.ndarray, sr: int) -> float:
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time", backtrack=True)
    return float(onsets[0]) if len(onsets) else 0.0


# --------------------------------------------------------------------------- render + DTW
def render_score(score: ScoreData, tempo_map: TempoMap, sr: int = ALIGN_SR) -> np.ndarray:
    """Additive render of melody (lead timbre) and harmony (piano timbre) — ADR-022."""
    events: list[tuple[float, float, int, str]] = []
    for notes, timbre in ((score.melody, "lead"), (score.harmony, "piano")):
        if not notes:
            continue
        on = tempo_map.to_seconds([n.onset_ql for n in notes])
        off = tempo_map.to_seconds([n.onset_ql + n.duration_ql for n in notes])
        events += [(float(a), float(b), n.pitch, timbre)
                   for a, b, n in zip(on, off, notes, strict=True)]
    return render_events(events, sr=sr)


def _dtw_hop(duration_s: float) -> int:
    """23 ms hop for clips up to 2.5 min, 46 ms beyond (cost matrix memory, ADR-021)."""
    return 512 if duration_s <= 150 else 1024


def dtw_features(y: np.ndarray, sr: int, hop: int) -> np.ndarray:
    """L2-normalised log chroma (12 rows) + one onset-strength row (ONSET_WEIGHT)."""
    c = np.log1p(10 * librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop))
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    n = min(c.shape[1], len(onset))
    c = c[:, :n] / (np.linalg.norm(c[:, :n], axis=0, keepdims=True) + 1e-9)
    onset = onset[:n] / (onset.max() + 1e-9)
    return np.vstack([c, ONSET_WEIGHT * onset[None, :]])


def dtw_time_map(reference: np.ndarray, performance: np.ndarray, sr: int = ALIGN_SR
                 ) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Align two signals with chroma DTW.

    Returns (ref_times, perf_times, quality, hop): a monotonic mapping sampled at every
    reference frame on the path, and quality = 1 - mean cosine cost along the path.
    Leading/trailing silence is trimmed before alignment and added back afterwards.
    """
    _, (r0, r1) = librosa.effects.trim(reference, top_db=40)
    _, (p0, p1) = librosa.effects.trim(performance, top_db=40)
    hop = _dtw_hop(float(max(r1 - r0, p1 - p0)) / sr)
    acc, path = librosa.sequence.dtw(X=dtw_features(reference[r0:r1], sr, hop),
                                     Y=dtw_features(performance[p0:p1], sr, hop),
                                     metric="cosine")
    path = path[::-1]
    quality = float(np.clip(1.0 - acc[-1, -1] / len(path), 0.0, 1.0))

    ref_frames = path[:, 0]
    perf_frames = path[:, 1].astype(float)
    unique = np.unique(ref_frames)
    perf_mean = np.array([perf_frames[ref_frames == f].mean() for f in unique])
    perf_mean = np.maximum.accumulate(perf_mean)
    ref_t = unique * hop / sr + r0 / sr
    perf_t = perf_mean * hop / sr + p0 / sr
    return ref_t, perf_t, quality, hop


def map_times(t: np.ndarray, ref_t: np.ndarray, perf_t: np.ndarray) -> np.ndarray:
    """Map reference times through a DTW time map; outside it, shift by the edge offset."""
    out = np.interp(t, ref_t, perf_t)
    out[t < ref_t[0]] = t[t < ref_t[0]] + (perf_t[0] - ref_t[0])
    out[t > ref_t[-1]] = t[t > ref_t[-1]] + (perf_t[-1] - ref_t[-1])
    return out


def dtw_tempo_map(score: ScoreData, performance: np.ndarray, sr: int = ALIGN_SR
                  ) -> tuple[TempoMap, float, dict[str, Any]]:
    """Synthesize the score at notated tempo, DTW-align to the performance, map beats."""
    ref_map = score_tempo_map(score)
    reference = render_score(score, ref_map, sr)
    ref_t, perf_t, quality, hop = dtw_time_map(reference, performance, sr)
    beat_ref = ref_map.to_seconds([b.onset_ql for b in score.beats])
    beat_perf = map_times(beat_ref, ref_t, perf_t)
    tm = _with_end(score.beats, beat_perf, score.end_ql)
    return tm, round(quality, 4), {"hop_s": round(hop / sr, 4),
                                   "feature": f"chroma_cqt+onset*{ONSET_WEIGHT}"}


# --------------------------------------------------------------------------- refinement
SNAP_TOLERANCE = 0.3        # snap only to a detected beat within 0.3 beat periods
MAX_INTERVAL_CHANGE = 0.35  # ...and only if the beat interval stays within +-35% of DTW's


def refine_with_beats(score: ScoreData, coarse: TempoMap, detected_beats: Sequence[float]
                      ) -> tuple[TempoMap, float]:
    """DTW gets beat *identity* right (which bar/beat is where) but jitters locally when the
    score's arrangement differs from the recording. A beat tracker has precise local timing
    but no identity. Combine: snap each DTW beat to the nearest tracked beat if it is close
    (SNAP_TOLERANCE of the local beat period) and keeps the inter-beat interval plausible;
    otherwise keep the DTW time. Works with double-time tracking (snaps to every other
    tracked beat); with half-time tracking, unsnapped beats keep their DTW time.

    Returns (refined map, fraction of beats snapped).
    """
    qls = np.array([b.onset_ql for b in score.beats])
    times = coarse.to_seconds(qls)
    det = np.sort(np.asarray(detected_beats, dtype=float))
    if len(det) < 2 or len(times) < 2:
        return coarse, 0.0
    periods = np.gradient(times)
    median_period = float(np.median(np.diff(times)))
    refined = times.copy()
    snapped = np.zeros(len(times), dtype=bool)
    for i, t in enumerate(times):
        j = int(np.argmin(np.abs(det - t)))
        if abs(det[j] - t) > SNAP_TOLERANCE * max(periods[i], 0.5 * median_period):
            continue
        if i > 0:
            interval = det[j] - refined[i - 1]
            expected = times[i] - times[i - 1]
            if expected < 0.5 * median_period:     # DTW collapsed beats here (local failure)
                expected = median_period
            if interval <= 0 or abs(interval / expected - 1) > MAX_INTERVAL_CHANGE:
                continue
        refined[i] = det[j]
        snapped[i] = True
    refined = np.maximum.accumulate(refined)
    return _with_end(score.beats, refined, score.end_ql), round(float(snapped.mean()), 4)


# --------------------------------------------------------------------------- render offset
OFFSET_TOLERANCE_S = 0.1     # a beat "follows the notated tempo" within +-100 ms of the offset
OFFSET_MIN_SHARE = 0.8       # below this share, the render doesn't follow the score's tempo


def shift_tempo_map(tm: TempoMap, offset_s: float) -> TempoMap:
    return tm.model_copy(update={"anchors_s": [round(s + offset_s, 5) for s in tm.anchors_s]})


def estimate_render_offset(score: ScoreData, recording: np.ndarray, sr: int = ALIGN_SR
                           ) -> tuple[float, float, float]:
    """Constant delay of a render of the score (MuseScore export, MP3 encoder padding) vs the
    notated tempo. DTW against our additive render gives a per-beat deviation; the *median*
    is the offset (DTW slips on single beats and on decaying tails — measured: 39 of 310
    beats off by 0.1-4 s while the render itself was strictly in time).

    Returns (offset_s, share of beats within OFFSET_TOLERANCE_S of the offset, dtw quality).
    """
    tm = score_tempo_map(score)
    reference = render_score(score, tm, sr)
    ref_t, perf_t, quality, _ = dtw_time_map(reference, recording, sr)
    notated = tm.to_seconds([b.onset_ql for b in score.beats])
    deviation = map_times(notated, ref_t, perf_t) - notated
    offset = float(np.median(deviation))
    share = float(np.mean(np.abs(deviation - offset) <= OFFSET_TOLERANCE_S))
    return round(offset, 4), round(share, 4), round(quality, 4)
