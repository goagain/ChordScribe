"""MusicXML -> ScoreData: repeats, sounding pitch, parts, beats, key, chords (ADR-018/019)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from music21 import (
    chord,
    converter,
    harmony,
    key,
    meter,
    note,
    repeat,
    stream,
)

from chordscribe.annotations.chord_infer import infer_chords
from chordscribe.annotations.models import ScoreBeat, ScoreChord, ScoreData, ScoreNote
from chordscribe.pipeline.models import TimeSignature
from chordscribe.theory import chord_from_pitch_classes

log = logging.getLogger("chordscribe.annotations")

ChordsFrom = Literal["auto", "symbols", "piano"]
ChordWindow = Literal["beat", "half_bar"]
_KEYBOARD_WORDS = ("piano", "keyboard", "keys", "organ", "rhodes", "guitar")


class ScoreError(ValueError):
    """The score can't be annotated as requested (missing part, no notes...)."""


# --------------------------------------------------------------------------- loading
def load_normalized(path: Path) -> tuple[stream.Score, list[int]]:
    """Parse, expand repeats, convert to sounding pitch. Returns (score, measure sequence)."""
    parsed = converter.parse(str(path))
    if not isinstance(parsed, stream.Score):
        raise ScoreError(f"{path.name} is not a multi-part score")
    jumps = [type(e).__name__ for e in parsed.recurse().getElementsByClass(
        repeat.RepeatExpression)]
    if jumps:
        log.warning("Score has jump markings (%s); music21 support for D.S./D.C./Coda is "
                    "partial — check the expanded measure sequence", ", ".join(sorted(set(jumps))))
    expanded = parsed.expandRepeats()
    sounding = expanded.toSoundingPitch(inPlace=False)
    first = sounding.parts[0].getElementsByClass(stream.Measure)
    sequence = [int(m.number) for m in first]
    return sounding, sequence


def part_label(part: stream.Part, index: int) -> str:
    if part.partName:
        return str(part.partName)
    inst = part.getInstrument(returnDefault=False)
    if inst is not None and inst.instrumentName:
        return str(inst.instrumentName)
    return f"Part {index + 1}"


def _resolve_one(query: str, parts: list[stream.Part], labels: list[str]) -> int:
    q = query.strip()
    if q.isdigit() and 1 <= int(q) <= len(parts):
        return int(q) - 1
    for i, lab in enumerate(labels):
        if q.lower() in lab.lower():
            return i
    raise ScoreError(f"No part matches {q!r}; parts are: "
                     + ", ".join(f"{i + 1}={lab}" for i, lab in enumerate(labels)))


def select_parts(score: stream.Score, query: str | None, role: Literal["melody", "harmony"],
                 exclude: Sequence[stream.Part] = ()) -> list[tuple[stream.Part, str]]:
    """Parts by comma-separated names/1-based indices ("1,2", "sax,女高"), else role defaults:

    * melody: the first transposing part, else the first part.
    * harmony: the grand-staff piano (all ``PartStaff`` parts — music21 splits a piano's
      right/left hand into two), else keyboard-named parts, else the last part; never a part
      already used for the melody.
    """
    parts = list(score.parts)
    labels = [part_label(p, i) for i, p in enumerate(parts)]
    if query:
        idx = [_resolve_one(q, parts, labels) for q in query.split(",") if q.strip()]
        return [(parts[i], labels[i]) for i in dict.fromkeys(idx)]
    candidates = [(p, lab) for p, lab in zip(parts, labels, strict=True)
                  if not any(p is e for e in exclude)]
    if role == "melody":
        for p, lab in candidates:
            inst = p.getInstrument(returnDefault=False)
            if inst is not None and inst.transposition is not None \
                    and inst.transposition.semitones != 0:
                return [(p, lab)]
        return candidates[:1]
    if not candidates:
        return []
    staves: list[tuple[stream.Part, str]] = [
        (p, lab) for p, lab in candidates if isinstance(p, stream.PartStaff)]
    if staves:
        return staves
    keyboard = [(p, lab) for p, lab in candidates
                if any(w in lab.lower() for w in _KEYBOARD_WORDS)]
    return keyboard[:1] or candidates[-1:]


def merge_monophonic(notes: list[ScoreNote]) -> list[ScoreNote]:
    """One melody line from several parts (e.g. a duet): a new onset takes over from the
    note sounding before it; simultaneous onsets keep the highest pitch."""
    out: list[ScoreNote] = []
    for n in sorted(notes, key=lambda x: (x.onset_ql, -x.pitch)):
        if out and n.onset_ql == out[-1].onset_ql:
            continue                                   # lower voice of a harmony
        if out and out[-1].onset_ql + out[-1].duration_ql > n.onset_ql:
            prev = out[-1]
            out[-1] = prev.model_copy(update={"duration_ql": n.onset_ql - prev.onset_ql})
        out.append(n)
    return out


# --------------------------------------------------------------------------- content
def extract_notes(part: stream.Part, label: str, top_only: bool) -> list[ScoreNote]:
    """Sounding notes with ties merged; chord symbols and grace notes excluded."""
    out: list[ScoreNote] = []
    for el in part.stripTies().flatten().notes:
        if isinstance(el, harmony.Harmony) or el.duration.isGrace \
                or el.duration.quarterLength <= 0:
            continue
        if isinstance(el, note.Note):
            midis = [el.pitch.midi]
        elif isinstance(el, chord.Chord):
            midis = sorted(p.midi for p in el.pitches)
            if top_only:
                midis = midis[-1:]
        else:
            continue
        for m in midis:
            out.append(ScoreNote(onset_ql=float(el.offset), duration_ql=float(el.quarterLength),
                                 pitch=int(m), part=label))
    out.sort(key=lambda n: (n.onset_ql, n.pitch))
    return out


def beat_timeline(part: stream.Part) -> tuple[list[ScoreBeat], float, TimeSignature]:
    """Every metrical beat of the expanded part, with bar positions; handles pickups and
    meter changes. Beat unit = the time signature's beat (dotted quarter in 6/8)."""
    beats: list[ScoreBeat] = []
    first_ts: TimeSignature | None = None
    end = 0.0
    measures = list(part.getElementsByClass(stream.Measure))
    current = meter.TimeSignature("4/4")
    for i, m in enumerate(measures):
        if m.timeSignature is not None:
            current = m.timeSignature
        if first_ts is None:
            first_ts = TimeSignature(numerator=current.numerator,
                                     denominator=current.denominator)
        beat_ql = float(current.beatDuration.quarterLength)
        bar_ql = float(current.barDuration.quarterLength)
        m_len = float(m.duration.quarterLength) or bar_ql
        start = float(m.offset)
        missing = bar_ql - m_len if (i == 0 and m_len < bar_ql - 1e-6) else 0.0
        for k in range(int(current.beatCount)):
            rel = k * beat_ql - missing
            if -1e-6 <= rel < m_len - 1e-6:
                beats.append(ScoreBeat(onset_ql=round(start + rel, 6), position=k + 1,
                                       measure=int(m.number)))
        end = max(end, start + m_len)
    return beats, end, first_ts or TimeSignature()


def tempo_marks(score: stream.Score) -> list[tuple[float, float]]:
    """(offset_ql, quarter-note BPM) segments; music21 supplies 120 when none are marked."""
    marks = score.parts[0].flatten().metronomeMarkBoundaries()
    return [(float(a), float(mm.getQuarterBPM())) for a, _, mm in marks]


def _m21_tonic(name: str) -> str:
    return name.replace("-", "b")


def score_key(score: stream.Score, preferred: stream.Part | None
              ) -> tuple[str, Literal["major", "minor"], Literal["score", "analyzed"]]:
    parts = ([preferred] if preferred is not None else []) + list(score.parts)
    for p in parts:
        found = list(p.flatten().getElementsByClass(key.KeySignature))
        if not found:
            continue
        ks = found[0]
        if isinstance(ks, key.Key) and ks.mode in ("major", "minor"):
            return _m21_tonic(ks.tonic.name), ks.mode, "score"  # type: ignore[return-value]
        analyzed = score.analyze("key")
        if analyzed.sharps == ks.sharps and analyzed.mode in ("major", "minor"):
            return _m21_tonic(analyzed.tonic.name), analyzed.mode, "analyzed"  # type: ignore[return-value]
        k = ks.asKey("major")
        return _m21_tonic(k.tonic.name), "major", "analyzed"
    analyzed = score.analyze("key")
    mode = analyzed.mode if analyzed.mode in ("major", "minor") else "major"
    return _m21_tonic(analyzed.tonic.name), mode, "analyzed"  # type: ignore[return-value]


def chord_symbol_to_harte(cs: harmony.ChordSymbol) -> str:
    """From actual pitch classes, not cs.chordKind (ADR-019)."""
    if isinstance(cs, harmony.NoChord) or not cs.pitches:
        return "N"
    root = cs.root().pitchClass
    bass = cs.bass().pitchClass if cs.bass() is not None else root
    pcs = {p.pitchClass for p in cs.pitches}
    return chord_from_pitch_classes(root, pcs, bass).to_harte()


def explicit_chords(score: stream.Score, preferred: stream.Part | None,
                    end_ql: float) -> list[ScoreChord]:
    """Chord symbols from all parts (preferred part wins on the same offset)."""
    by_offset: dict[float, str] = {}
    parts = list(score.parts)
    if preferred is not None:
        parts = [p for p in parts if p is not preferred] + [preferred]  # preferred last = wins
    for p in parts:
        for cs in p.flatten().getElementsByClass(harmony.ChordSymbol):
            by_offset[round(float(cs.offset), 6)] = chord_symbol_to_harte(cs)
    onsets = sorted(by_offset)
    out: list[ScoreChord] = []
    for i, on in enumerate(onsets):
        nxt = onsets[i + 1] if i + 1 < len(onsets) else end_ql
        if nxt > on:
            out.append(ScoreChord(onset_ql=on, duration_ql=nxt - on, label=by_offset[on],
                                  source="explicit"))
    return out


# --------------------------------------------------------------------------- top level
def extract_score(path: Path, melody_query: str | None = None,
                  harmony_query: str | None = None, chords_from: ChordsFrom = "auto",
                  chord_window: ChordWindow = "beat") -> ScoreData:
    score, sequence = load_normalized(path)
    mel = select_parts(score, melody_query, "melody")
    if not mel:
        raise ScoreError("Score has no parts")
    harm = select_parts(score, harmony_query, "harmony", exclude=[p for p, _ in mel])
    harm = [(p, lab) for p, lab in harm if not any(p is m for m, _ in mel)]
    mel_label = " + ".join(lab for _, lab in mel)
    harm_label = " + ".join(dict.fromkeys(lab for _, lab in harm)) if harm else None

    melody = merge_monophonic([n for p, lab in mel for n in extract_notes(p, lab, top_only=True)])
    if not melody:
        raise ScoreError(f"Melody part(s) {mel_label!r} have no notes")
    harmony_notes = sorted((n for p, lab in harm for n in extract_notes(p, lab, top_only=False)),
                           key=lambda n: (n.onset_ql, n.pitch))

    beats, end_ql, ts = beat_timeline(mel[0][0])
    harm_first = harm[0][0] if harm else None
    tonic, mode, key_source = score_key(score, harm_first)

    chords: list[ScoreChord] = []
    if chords_from in ("auto", "symbols"):
        chords = explicit_chords(score, harm_first, end_ql)
        if chords_from == "symbols" and not chords:
            raise ScoreError("--chords-from symbols, but the score has no chord symbols")
    if not chords and chords_from in ("auto", "piano"):
        if not harmony_notes:
            log.warning("No chord symbols and no harmony part: chords will be empty")
        else:
            chords = infer_chords(harmony_notes, beats, end_ql, ts.numerator, chord_window)

    return ScoreData(
        title=path.stem, melody_part=mel_label, harmony_part=harm_label, melody=melody,
        harmony=harmony_notes, beats=beats, chords=chords, key_tonic=tonic, key_mode=mode,
        key_source=key_source, time_signature=ts, tempo_marks=tempo_marks(score),
        end_ql=end_ql, measure_sequence=sequence,
    )
