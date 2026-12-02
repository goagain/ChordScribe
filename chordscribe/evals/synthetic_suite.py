"""The synthetic eval suite: royalty-free songs with exact ground truth, regenerable in CI.

Each song is designed to probe one thing the recognizer must handle (key, tempo, meter,
minor mode, seventh chords, inversions, no drums). Melodies are generated deterministically
from chord tones so the suite is fully defined by this file.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from chordscribe.annotations.annotate import write_item
from chordscribe.annotations.models import (
    AlignmentInfo,
    AnnotationItem,
    AudioInfo,
    AudioRecipe,
    FileInfo,
    ItemTags,
    TempoMap,
    TimedChord,
)
from chordscribe.pipeline.audio_io import save_wav, sha256_file
from chordscribe.pipeline.models import Note, TimeSignature
from chordscribe.synth import SynthSong, render
from chordscribe.theory import Chord

SUITE_SR = 22050


def chord_tone_melody(chords: list[tuple[str, float]], seed: int,
                      low: int = 62, high: int = 79) -> list[tuple[int | None, float]]:
    """One note per beat (occasional half-beat pairs and rests) on tones of the current
    chord, moving by small steps within [low, high]. Deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    out: list[tuple[int | None, float]] = []
    prev = (low + high) // 2
    for label, beats in chords:
        chord = Chord.parse(label)
        tones = sorted(m for m in range(low, high + 1) if m % 12 in chord.pitch_classes)
        for b in range(int(beats)):
            if b == int(beats) - 1 and rng.random() < 0.15:
                out.append((None, 1.0))
                continue
            near = sorted(tones, key=lambda m: abs(m - prev))[:3]
            pitch = int(rng.choice(near))
            if rng.random() < 0.25:
                second = int(rng.choice(near))
                out += [(pitch, 0.5), (second, 0.5)]
                prev = second
            else:
                out.append((pitch, 1.0))
                prev = pitch
    return out


def _song(chords: list[tuple[str, float]], seed: int, **kw: object) -> SynthSong:
    return SynthSong(chords=chords, melody=chord_tone_melody(chords, seed), **kw)  # type: ignore[arg-type]


SUITE: dict[str, tuple[SynthSong, str]] = {
    # name: (song, genre)
    "pop_c_100": (_song([("C", 4), ("G", 4), ("A:min", 4), ("F", 4)] * 2, 1,
                        bpm=100, key="C major"), "pop"),
    "pop_g_120": (_song([("G", 4), ("D", 4), ("E:min", 4), ("C", 4)] * 2, 2,
                        bpm=120, key="G major"), "pop"),
    "minor_a_90": (_song([("A:min", 4), ("F", 4), ("C", 4), ("G", 4)] * 2, 3,
                         bpm=90, key="A minor"), "pop"),
    "ballad_eb_70": (_song([("Eb", 2), ("Eb/3", 2), ("Ab", 2), ("Bb", 2), ("C:min", 4),
                            ("Ab", 2), ("Bb", 2)] * 2, 4, bpm=70, key="Eb major"), "ballad"),
    "jazz_f_110": (_song([("G:min7", 4), ("C:7", 4), ("F:maj7", 4), ("D:7", 4)] * 2, 5,
                         bpm=110, key="F major"), "jazz"),
    "waltz_d_140": (_song([("D", 3), ("A", 3), ("B:min", 3), ("G", 3)] * 3, 6,
                          bpm=140, meter=3, key="D major"), "waltz"),
    "fast_e_150": (_song([("E", 4), ("B", 4), ("C#:min", 4), ("A", 4)] * 3, 7,
                         bpm=150, key="E major"), "rock"),
    "nodrums_bb_96": (_song([("Bb", 4), ("F", 4), ("G:min", 4), ("Eb", 4)] * 2, 8,
                            bpm=96, drums=False, key="Bb major"), "pop"),
}


def render_suite_song(name: str, sr: int = SUITE_SR) -> np.ndarray:
    song, _ = SUITE[name]
    y, _ = render(song, sr=sr)
    return y


def _song_hash(song: SynthSong) -> str:
    blob = json.dumps(song.__dict__, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def write_suite(out_root: Path, audio_dir: Path) -> list[Path]:
    """Render every suite song to audio_dir and write its annotation item."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, (song, genre) in SUITE.items():
        y, truth = render(song, sr=SUITE_SR)
        wav = audio_dir / f"synth_{name}.wav"
        save_wav(wav, y, SUITE_SR)
        tonic, mode = truth.key.split()
        beat = 60.0 / song.bpm
        notes = [Note(start=s, end=e, pitch=m) for s, e, m in truth.notes]
        item = AnnotationItem(
            id=f"synth_{name}", title=f"Synthetic suite: {name}", created_at=datetime.now(UTC),
            source_score=FileInfo(filename="chordscribe/evals/synthetic_suite.py",
                                  sha256=_song_hash(song)),
            audio=AudioInfo(filename=wav.name, sha256=sha256_file(wav),
                            duration_s=round(len(y) / SUITE_SR, 4)),
            tags=ItemTags(difficulty="synthetic", license="original", label_quality="gold",
                          genre=genre, extra=["suite"]),
            key_tonic=tonic, key_mode=mode, key_source="score",  # type: ignore[arg-type]
            time_signature=TimeSignature(numerator=song.meter, denominator=4),
            tempo_bpm=song.bpm,
            alignment=AlignmentInfo(method="score", quality=1.0,
                                    notes="synthesized from the song definition"),
            tempo_map=TempoMap(anchors_ql=[float(i) for i in range(len(truth.beats))],
                               anchors_s=[round(i * beat, 5) for i in range(len(truth.beats))]),
            beats=truth.beats, beat_positions=truth.beat_positions,
            chords=[TimedChord(start=s, end=e, label=lab, source="explicit")
                    for s, e, lab in truth.chords],
            chord_provenance="explicit", melody_part="synth lead", harmony_part="synth comp",
            melody_file="melody.json",
            audio_recipe=AudioRecipe(kind="synth_suite", name=name, sample_rate=SUITE_SR),
        )
        written.append(write_item(item, notes, out_root))
    return written
