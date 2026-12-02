"""Stage 8 — MusicXML (music21), audio-aligned MIDI (mido), optional PDF (MuseScore) (ADR-011)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import mido
from music21 import (
    clef,
    harmony,
    instrument,
    interval,
    key,
    metadata,
    meter,
    note,
    pitch,
    stream,
    tempo,
)

from chordscribe.config import ScoreConfig
from chordscribe.pipeline.base import Stage, StageContext
from chordscribe.pipeline.models import (
    KeyEstimate,
    Melody,
    QuantizedScore,
    ScoreArtifacts,
    ScoreInput,
)
from chordscribe.theory import Chord, key_prefers_flats, pc_to_name

# Written pitch = sounding pitch + this interval (music21 interval names).
TRANSPOSITIONS: dict[str, tuple[str, str]] = {
    "concert": ("P1", "Concert pitch"),
    "trumpet": ("M2", "Trumpet in Bb"),
    "clarinet": ("M2", "Clarinet in Bb"),
    "tenor_sax": ("M9", "Tenor Saxophone"),
    "alto_sax": ("M6", "Alto Saxophone"),
    "bari_sax": ("M13", "Baritone Saxophone"),
    "horn": ("P5", "Horn in F"),
}

_MUSESCORE_CANDIDATES = [
    r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe",
    r"C:\Program Files\MuseScore 3\bin\MuseScore3.exe",
    "/Applications/MuseScore 4.app/Contents/MacOS/mscore",
    "/Applications/MuseScore 3.app/Contents/MacOS/mscore",
]


def _m21_name(name: str) -> str:
    """'Bb' -> 'B-' (music21 flat syntax)."""
    return name[0] + name[1:].replace("b", "-")


def build_score(q: QuantizedScore, k: KeyEstimate, title: str) -> stream.Score:
    flats = key_prefers_flats(k.tonic_pc, k.mode)
    ql = 4.0 / q.time_signature.denominator          # quarter lengths per beat

    part = stream.Part()
    part.partName = "Melody"
    part.insert(0, instrument.Instrument())
    # A melody line is always treble clef (8vb for low voices), never auto-picked bass clef.
    pitches = sorted(n.pitch for n in q.notes)
    low_voice = bool(pitches) and pitches[len(pitches) // 2] < 55
    part.insert(0, clef.Treble8vbClef() if low_voice else clef.TrebleClef())
    part.insert(0, meter.TimeSignature(str(q.time_signature)))
    part.insert(0, key.Key(_m21_name(k.tonic), k.mode))
    part.insert(0, tempo.MetronomeMark(number=round(q.tempo_bpm)))

    for n in q.notes:
        p = pitch.Pitch(_m21_name(pc_to_name(n.pitch % 12, flats)) + str(n.pitch // 12 - 1))
        part.insert(n.onset_beats * ql, note.Note(p, quarterLength=n.duration_beats * ql))

    # Pad the tail to the last full bar with ONE explicit rest, fill interior gaps, then let
    # music21 split into measures, tie across barlines and beam.
    end = q.total_beats * ql
    content_end = max([n.offset + n.quarterLength for n in part.notesAndRests] + [0.0])
    if end > content_end + 1e-6:
        part.insert(content_end, note.Rest(quarterLength=end - content_end))
    part.makeRests(fillGaps=True, inPlace=True)
    notated = part.makeNotation()

    # Chord symbols go into the *finished* measures. Inserted before notation, a chord that
    # falls inside a sustained note made music21 split bars into two voices (invalid voice 0
    # + a full-bar rest), and MuseScore then dropped the melody — found on a real MV.
    measures = list(notated.getElementsByClass(stream.Measure))
    for c in q.chords:
        cs = _chord_symbol(Chord.parse(c.label), flats)
        off = c.onset_beats * ql
        target = next((m for m in measures if m.offset <= off < m.offset + m.quarterLength), None)
        if cs is not None and target is not None:
            target.insert(off - target.offset, cs)

    score = stream.Score()
    score.insert(0, metadata.Metadata(title=title, composer="ChordScribe"))
    score.insert(0, notated)
    return score


_SIMPLER_QUALITY = {"maj9": "maj7", "min9": "min7", "9": "7", "minmaj7": "min",
                    "maj6": "maj", "min6": "min"}


def _chord_symbol(chord: Chord, flats: bool) -> harmony.ChordSymbol | None:
    """music21 ChordSymbol for a chord; falls back to a simpler quality when music21 can't
    parse the figure (it rejects e.g. 'Cmaj9'). None for N/X."""
    if chord.is_no_chord:
        return None
    candidates = [chord]
    if chord.quality in _SIMPLER_QUALITY:
        assert chord.root is not None
        candidates.append(Chord.from_parts(chord.root, _SIMPLER_QUALITY[chord.quality]))
    for c in candidates:
        try:
            cs = harmony.ChordSymbol(_m21_name_figure(c.to_figure(prefer_flats=flats)))
        except ValueError:
            continue
        cs.writeAsChord = False
        return cs
    return None


def _m21_name_figure(fig: str) -> str:
    """Convert root/bass flats in a lead-sheet figure ('Bbmaj7/Db') to music21 ('B-maj7/D-')."""
    root_part, _, bass_part = fig.partition("/")
    def conv(s: str) -> str:
        if len(s) > 1 and s[1] == "b":
            return s[0] + "-" + s[2:]
        return s
    return conv(root_part) + (("/" + conv(bass_part)) if bass_part else "")


def transpose_for(score: stream.Score, instrument_name: str) -> stream.Score:
    iv_name, label = TRANSPOSITIONS[instrument_name]
    written = score.transpose(interval.Interval(iv_name), inPlace=False)
    for p in written.parts:
        p.partName = label
    return written


def write_midi(melody: Melody, path: Path, program: int = 0) -> None:
    """Melody at real (unquantized) times. 120 BPM, 480 ticks/beat -> 960 ticks per second."""
    tpb = 480
    ticks_per_s = tpb * 2
    mid = mido.MidiFile(ticks_per_beat=tpb)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))
    track.append(mido.Message("program_change", program=program, time=0))
    events: list[tuple[int, int, mido.Message]] = []
    for n in melody.notes:
        on, off = round(n.start * ticks_per_s), round(n.end * ticks_per_s)
        events.append((on, 1, mido.Message("note_on", note=n.pitch, velocity=n.velocity)))
        events.append((off, 0, mido.Message("note_off", note=n.pitch, velocity=0)))
    events.sort(key=lambda e: (e[0], e[1]))  # note_off before note_on at the same tick
    now = 0
    for tick, _, msg in events:
        track.append(msg.copy(time=tick - now))
        now = tick
    mid.save(str(path))


def find_musescore() -> str | None:
    env = os.environ.get("MUSESCORE_PATH")
    if env and Path(env).exists():
        return env
    for name in ("mscore", "mscore4", "MuseScore4", "musescore"):
        exe = shutil.which(name)
        if exe:
            return exe
    return next((c for c in _MUSESCORE_CANDIDATES if Path(c).exists()), None)


def export_pdf(musicxml: Path, pdf: Path, log: Any) -> bool:
    exe = find_musescore()
    if exe is None:
        log.info("MuseScore not found (set MUSESCORE_PATH); skipping PDF")
        return False
    try:
        proc = subprocess.run([exe, "-o", str(pdf), str(musicxml)], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=180)
    except subprocess.TimeoutExpired:
        log.warning("MuseScore timed out; skipping PDF")
        return False
    if proc.returncode != 0 or not pdf.exists():
        log.warning("MuseScore PDF export failed: %s", proc.stderr.strip()[-500:])
        return False
    return True


class ScoreStage(Stage[ScoreInput, ScoreArtifacts]):
    name = "score"
    version = "3"  # v3: no phantom second voice when padding; maj9 fallback
    output_model = ScoreArtifacts

    def __init__(self, config: ScoreConfig) -> None:
        self.config = config

    def config_fingerprint(self) -> dict[str, Any]:
        # The PDF depends on the MuseScore install, so whether one exists is part of the key.
        return {**self.config.model_dump(),
                "musescore": bool(self.config.pdf and find_musescore())}

    def run(self, inp: ScoreInput, ctx: StageContext) -> ScoreArtifacts:
        score = build_score(inp.quantized, inp.key, inp.title)
        xml = ctx.artifact_path("score.musicxml")
        score.write("musicxml", fp=str(xml))
        write_midi(inp.melody, ctx.artifact_path("melody.mid"))

        pdf_ref = None
        if self.config.pdf and export_pdf(xml, ctx.artifact_path("score.pdf"), ctx.log):
            pdf_ref = ctx.artifact_ref("score.pdf")

        transposed_ref = None
        if self.config.instrument != "concert":
            name = f"score_{self.config.instrument}.musicxml"
            transpose_for(score, self.config.instrument).write("musicxml",
                                                               fp=str(ctx.artifact_path(name)))
            transposed_ref = ctx.artifact_ref(name)

        return ScoreArtifacts(musicxml_path=ctx.artifact_ref("score.musicxml"),
                              midi_path=ctx.artifact_ref("melody.mid"), pdf_path=pdf_ref,
                              transposed_musicxml_path=transposed_ref,
                              instrument=self.config.instrument)
