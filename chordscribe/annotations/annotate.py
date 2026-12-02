"""`chordscribe annotate`: score (+ optional recording) -> one annotation item directory."""

from __future__ import annotations

import logging
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np

from chordscribe.annotations import alignment
from chordscribe.annotations.lab_io import write_beats, write_lab
from chordscribe.annotations.models import (
    AlignmentInfo,
    AlignMethod,
    AnnotationItem,
    AudioInfo,
    AudioRecipe,
    Difficulty,
    FileInfo,
    ItemTags,
    LabelQuality,
    License,
    MelodyFile,
    ScoreData,
    TempoMap,
    TimedChord,
)
from chordscribe.annotations.score_io import ChordsFrom, ChordWindow, extract_score
from chordscribe.pipeline.audio_io import load_audio, save_wav, sha256_file
from chordscribe.pipeline.models import Melody, Note
from chordscribe.pipeline.score import find_musescore, write_midi
from chordscribe.synth import render_events
from chordscribe.theory import Chord

log = logging.getLogger("chordscribe.annotations")



@dataclass
class AnnotateOptions:
    item_id: str | None = None
    melody_part: str | None = None
    harmony_part: str | None = None
    chords_from: ChordsFrom = "auto"
    chord_window: ChordWindow = "beat"
    audio: Path | None = None
    audio_stream: int | None = None     # track of a multi-track recording (0-based)
    align: Literal["auto", "score", "fixed", "beats", "dtw"] = "auto"
    bpm: float | None = None
    refine: Literal["none", "librosa", "madmom"] = "librosa"   # dtw: snap beats to a tracker
    offset_s: float | None = None
    render: Path | None = None
    renderer: Literal["additive", "musescore"] = "additive"
    difficulty: Difficulty | None = None
    genre: str | None = None
    license: License = "copyrighted"
    label_quality: LabelQuality = "gold"
    out_root: Path = Path("data/annotations")
    check_audio: bool = False
    check_dir: Path = Path("data/audio")   # gitignored
    extra_tags: list[str] = field(default_factory=list)


def slugify(text: str) -> str:
    slug = re.sub(r"[^\w]+", "_", text.lower(), flags=re.UNICODE).strip("_")
    return slug or "item"


# --------------------------------------------------------------------------- timing
def load_recording(path: Path, sr: int, audio_stream: int | None = None) -> np.ndarray:
    """Mono signal from any audio/video file (ffmpeg decode; selects the audio stream)."""
    from chordscribe.pipeline.extract import decode_audio

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "rec.wav"
        decode_audio(path, wav, sample_rate=sr, audio_stream=audio_stream, channels=1)
        y, _ = load_audio(wav, sr=sr)
    return y


def _align(score: ScoreData, opts: AnnotateOptions, audio: Path | None
           ) -> tuple[TempoMap, AlignmentInfo]:
    method: AlignMethod
    if audio is None:
        method = "score"
    elif opts.align == "auto":
        method = "fixed" if opts.bpm else "dtw"
    else:
        method = opts.align  # type: ignore[assignment]

    if method == "score":
        if audio is None:                     # labels at notated tempo, no recording
            return alignment.score_tempo_map(score), AlignmentInfo(
                method="score", quality=1.0, params={"tempo_marks": score.tempo_marks})
        # A recording rendered from the score (e.g. a MuseScore export): notated tempo plus
        # the render's constant delay, estimated from the audio.
        y = load_recording(audio, alignment.ALIGN_SR, opts.audio_stream)
        return _score_with_offset(score, y, {"tempo_marks": score.tempo_marks})
    if method == "fixed":
        if opts.bpm is None:
            raise ValueError("--align fixed needs --bpm (and usually --offset)")
        offset = opts.offset_s or 0.0
        return alignment.fixed_tempo_map(score, opts.bpm, offset), AlignmentInfo(
            method="fixed", params={"bpm": opts.bpm, "offset_s": offset})

    assert audio is not None
    sr = alignment.ALIGN_SR
    y = load_recording(audio, sr, opts.audio_stream)
    if method == "beats":
        from chordscribe.pipeline.rhythm import librosa_beat_grid

        grid = librosa_beat_grid(y, sr)
        if grid is None:
            raise ValueError("Beat tracker found no beats in the recording")
        anchor = opts.offset_s if opts.offset_s is not None else alignment.first_onset_time(y, sr)
        tm, quality, params = alignment.beats_tempo_map(score, grid.beats, anchor)
        return tm, AlignmentInfo(method="beats", quality=quality, params=params)

    tm, quality, params = alignment.dtw_tempo_map(score, y, sr)
    if opts.refine != "none":
        tracked = _track_beats(y, sr, opts.refine)
        if tracked:
            tm, snapped = alignment.refine_with_beats(score, tm, tracked)
            params = {**params, "refine": opts.refine, "beats_snapped": snapped}
            if snapped < 0.5:
                log.warning("Only %.0f%% of beats snapped to tracked beats; beat times are "
                            "mostly DTW-level precision", snapped * 100)
    if quality < 0.6:
        log.warning("Low DTW alignment quality %.2f — check the recording matches the score "
                    "(repeats, transposition, cuts)", quality)
    return tm, AlignmentInfo(method="dtw", quality=quality, params=params)


def _score_with_offset(score: ScoreData, recording: np.ndarray, params: dict[str, object]
                       ) -> tuple[TempoMap, AlignmentInfo]:
    """Notated tempo shifted by the render's estimated constant offset (ADR-022)."""
    offset, share, quality = alignment.estimate_render_offset(score, recording)
    tm = alignment.shift_tempo_map(alignment.score_tempo_map(score), offset)
    log.info("Render offset %+.0f ms; %.0f%% of beats follow the notated tempo within "
             "%.0f ms", offset * 1000, share * 100, alignment.OFFSET_TOLERANCE_S * 1000)
    if share < alignment.OFFSET_MIN_SHARE:
        log.warning("Only %.0f%% of beats follow the notated tempo — the render has tempo "
                    "changes (fermatas? ritardando? swing?). Use --align dtw instead.",
                    share * 100)
    return tm, AlignmentInfo(method="score", quality=share,
                             params={**params, "offset_s": offset,
                                     "beats_within_100ms": share, "dtw_quality": quality})


def _track_beats(y: np.ndarray, sr: int, tracker: str) -> list[float]:
    from chordscribe.pipeline.rhythm import librosa_beat_grid, madmom_beat_grid

    if tracker == "madmom":
        import librosa

        grid = madmom_beat_grid(librosa.resample(y, orig_sr=sr, target_sr=44100), 44100)
    else:
        grid = librosa_beat_grid(y, sr)
    return grid.beats if grid is not None else []


# --------------------------------------------------------------------------- rendering
def _render(score: ScoreData, score_path: Path, opts: AnnotateOptions, out: Path
            ) -> tuple[TempoMap, AlignmentInfo]:
    """Write a synthetic recording of the score and return the tempo map that aligns the
    labels with it (ADR-022): exact for the additive render; for MuseScore, the notated
    tempo plus the estimated constant offset."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tm = alignment.score_tempo_map(score)
    additive = alignment.render_score(score, tm, alignment.ALIGN_SR)
    if opts.renderer == "additive":
        save_wav(out, additive, alignment.ALIGN_SR)
        return tm, AlignmentInfo(method="score", quality=1.0, params={"renderer": "additive"},
                                 notes="additive render: exact alignment by construction")

    exe = find_musescore()
    if exe is None:
        raise ValueError("--renderer musescore, but MuseScore was not found (MUSESCORE_PATH)")
    proc = subprocess.run([exe, "-o", str(out), str(score_path)], capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=600)
    if proc.returncode != 0 or not out.exists():
        raise ValueError(f"MuseScore audio export failed: {proc.stderr.strip()[-300:]}")
    rendered, _ = load_audio(out, sr=alignment.ALIGN_SR)
    return _score_with_offset(score, rendered, {"renderer": "musescore"})


def alignment_check_audio(y: np.ndarray, sr: int, item: AnnotationItem) -> np.ndarray:
    """Recording + beat clicks (accented downbeats) + soft chord-root bass tones."""
    events: list[tuple[float, float, int, str]] = []
    for c in item.chords:
        chord = Chord.parse(c.label)
        if not chord.is_no_chord:
            events.append((c.start, c.end, 36 + chord.bass_pc, "lead"))
    roots = render_events(events, sr=sr) if events else np.zeros(1, dtype=np.float32)
    n = max(len(y), len(roots))
    out = np.zeros(n, dtype=np.float32)
    out[: len(y)] += 0.6 * y / max(1e-9, float(np.abs(y).max()))
    out[: len(roots)] += 0.25 * roots
    click_len = int(0.03 * sr)
    t = np.arange(click_len) / sr
    for time, pos in zip(item.beats, item.beat_positions, strict=True):
        freq, gain = (1760.0, 0.5) if pos == 1 else (1100.0, 0.3)
        a = int(time * sr)
        if 0 <= a < n:
            click = gain * np.sin(2 * np.pi * freq * t) * np.exp(-t * 120)
            out[a:a + click_len] += click[: n - a]
    return out / max(1e-9, float(np.abs(out).max())) * 0.89


# --------------------------------------------------------------------------- main
def annotate(score_path: Path, opts: AnnotateOptions) -> tuple[AnnotationItem, Path]:
    score = extract_score(score_path, opts.melody_part, opts.harmony_part, opts.chords_from,
                          opts.chord_window)
    log.info("Parts: melody=%r harmony=%r; %d melody notes, %d chords (%s), key %s %s (%s)",
             score.melody_part, score.harmony_part, len(score.melody), len(score.chords),
             _provenance(score), score.key_tonic, score.key_mode, score.key_source)
    log.debug("Expanded measure sequence: %s", score.measure_sequence)

    if opts.render is not None and opts.audio is not None:
        raise ValueError("Use either --audio (align a recording) or --render (synthesize)")
    audio_path = opts.audio
    if opts.render is not None:
        tempo_map, align_info = _render(score, score_path, opts, opts.render)
        audio_path = opts.render
    else:
        tempo_map, align_info = _align(score, opts, audio_path)

    item_id = opts.item_id or slugify(score_path.stem + ("_synth" if opts.render else ""))
    difficulty: Difficulty = opts.difficulty or ("synthetic" if opts.render or audio_path is None
                                                 else "full_mix")
    audio_info = None
    recording: np.ndarray | None = None
    if audio_path is not None:
        stream = opts.audio_stream if opts.render is None else None
        recording = load_recording(audio_path, alignment.ALIGN_SR, stream)
        audio_info = AudioInfo(filename=audio_path.name, sha256=sha256_file(audio_path),
                               duration_s=round(len(recording) / alignment.ALIGN_SR, 4),
                               audio_stream=stream)

    beat_times = tempo_map.to_seconds([b.onset_ql for b in score.beats])
    chords = []
    for c in score.chords:
        start, end = tempo_map.to_seconds([c.onset_ql, c.onset_ql + c.duration_ql])
        chords.append(TimedChord(start=round(float(start), 4), end=round(float(end), 4),
                                 label=c.label, source=c.source, confidence=c.confidence))
    notes = []
    for n in score.melody:
        start, end = tempo_map.to_seconds([n.onset_ql, n.onset_ql + n.duration_ql])
        if end > 0:
            notes.append(Note(start=round(max(0.0, float(start)), 4),
                              end=round(float(end), 4), pitch=n.pitch))

    local_melody = opts.license == "copyrighted"
    recipe = None
    if opts.render is not None:
        try:   # only reproducible elsewhere if the score lives in the repo
            score_rel = score_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
            recipe = AudioRecipe(kind="render_score", score=score_rel, renderer=opts.renderer,
                                 melody_part=opts.melody_part, harmony_part=opts.harmony_part,
                                 sample_rate=alignment.ALIGN_SR)
        except ValueError:
            recipe = None
    item = AnnotationItem(
        id=item_id, title=score.title, created_at=datetime.now(UTC),
        source_score=FileInfo(filename=score_path.name, sha256=sha256_file(score_path)),
        audio=audio_info,
        tags=ItemTags(difficulty=difficulty, license=opts.license,
                      label_quality=opts.label_quality, genre=opts.genre,
                      extra=opts.extra_tags),
        key_tonic=score.key_tonic, key_mode=score.key_mode, key_source=score.key_source,
        time_signature=score.time_signature,
        tempo_bpm=score.tempo_marks[0][1] if score.tempo_marks else 120.0,
        alignment=align_info, tempo_map=tempo_map,
        beats=[round(float(t), 4) for t in beat_times],
        beat_positions=[b.position for b in score.beats],
        chords=chords, chord_provenance=_provenance(score),
        melody_part=score.melody_part, harmony_part=score.harmony_part,
        melody_file="melody.local.json" if local_melody else "melody.json",
        audio_recipe=recipe,
    )
    item_dir = write_item(item, notes, opts.out_root)

    if opts.check_audio and recording is not None:
        opts.check_dir.mkdir(parents=True, exist_ok=True)
        check = opts.check_dir / f"{item_id}.check.wav"
        save_wav(check, alignment_check_audio(recording, alignment.ALIGN_SR, item),
                 alignment.ALIGN_SR)
        log.info("Alignment check audio: %s (listen: clicks on beats, bass on chord roots)",
                 check)
    return item, item_dir


def _provenance(score: ScoreData) -> Literal["explicit", "inferred", "mixed", "none"]:
    sources = {c.source for c in score.chords}
    if not sources:
        return "none"
    return "mixed" if len(sources) > 1 else sources.pop()  # type: ignore[return-value]


def write_item(item: AnnotationItem, notes: list[Note], out_root: Path) -> Path:
    d = out_root / item.id
    d.mkdir(parents=True, exist_ok=True)
    end = item.audio.duration_s if item.audio else (item.chords[-1].end if item.chords else None)
    write_lab([(c.start, c.end, c.label) for c in item.chords], d / "chords.lab", end=end)
    write_beats(item.beats, item.beat_positions, d / "beats.txt")
    stem = Path(item.melody_file).stem              # "melody" or "melody.local"
    (d / item.melody_file).write_text(
        MelodyFile(item_id=item.id, notes=notes).model_dump_json(indent=2),
            encoding="utf-8", newline="\n")
    write_midi(Melody(notes=notes, backend="annotation"), d / f"{stem}.mid")
    (d / "annotation.json").write_text(item.model_dump_json(indent=2),
        encoding="utf-8", newline="\n")
    return d


def load_item(item_dir: Path) -> tuple[AnnotationItem, list[Note] | None]:
    """Load an item; melody is None if its local-only melody file is absent (ADR-023)."""
    item = AnnotationItem.model_validate_json(
        (item_dir / "annotation.json").read_text(encoding="utf-8"))
    melody_path = item_dir / item.melody_file
    if not melody_path.exists():
        return item, None
    return item, MelodyFile.model_validate_json(melody_path.read_text(encoding="utf-8")).notes
