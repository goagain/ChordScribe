"""`chordscribe` command-line interface."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Annotated

import typer

from chordscribe.config import PipelineConfig
from chordscribe.pipeline.base import StageError
from chordscribe.pipeline.models import AnalysisResult

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Agentic music transcription: chords, melody, key, rhythm -> sheet music.")


@app.callback()
def _main(
    trace: Annotated[str | None, typer.Option(
        "--trace", envvar="CHORDSCRIBE_TRACING",
        help="OpenTelemetry export: none | console | otlp (OTEL_EXPORTER_OTLP_ENDPOINT)")
    ] = None,
) -> None:
    """ChordScribe CLI."""
    if trace and trace != "none":
        import atexit

        from chordscribe.observability import setup_tracing, shutdown_tracing

        setup_tracing(trace)  # type: ignore[arg-type]
        atexit.register(shutdown_tracing)          # flush the last batch of spans
    # Windows consoles may use a legacy code page (GBK, cp1252): never crash on ✅ or —.
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(errors="replace")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(levelname)-7s %(name)s: %(message)s")
    for noisy in ("numba", "matplotlib", "urllib3", "h5py"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@app.command()
def run(
    input: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Audio/video file")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output directory")] = Path("out"),
    config: Annotated[Path | None, typer.Option(help="TOML config file")] = None,
    separator: Annotated[str | None, typer.Option(help="demucs | passthrough")] = None,
    no_separate: Annotated[bool, typer.Option("--no-separate",
                                              help="Shortcut for --separator passthrough")] = False,
    rhythm: Annotated[str | None, typer.Option(help="librosa | madmom")] = None,
    chords: Annotated[str | None, typer.Option(help="template_hmm | madmom")] = None,
    vocab: Annotated[str | None, typer.Option(help="majmin | sevenths")] = None,
    melody: Annotated[str | None, typer.Option(help="pyin | crepe")] = None,
    melody_source: Annotated[str | None, typer.Option(
        help="auto | vocals | other | mixture (use 'other' for instrumental leads)")] = None,
    instrument: Annotated[str | None, typer.Option(
        help="Also write a transposed part: alto_sax, tenor_sax, bari_sax, trumpet, clarinet, horn")
    ] = None,
    max_duration: Annotated[float | None, typer.Option(help="Seconds to keep (default 90)")] = None,
    start: Annotated[float | None, typer.Option(help="Start offset in seconds")] = None,
    audio_stream: Annotated[int | None, typer.Option(
        help="0-based audio stream for multi-track files (e.g. 1 = KTV backing track)")] = None,
    device: Annotated[str | None, typer.Option(help="auto | cuda | mps | cpu")] = None,
    no_pdf: Annotated[bool, typer.Option("--no-pdf", help="Skip MuseScore PDF export")] = False,
    agent: Annotated[bool, typer.Option("--agent", help="LLM review of low-confidence chords")
                     ] = False,
    llm_provider: Annotated[str | None, typer.Option(help="anthropic | heuristic")] = None,
    routing: Annotated[str | None, typer.Option(help="cascade | strong | cheap")] = None,
    explain: Annotated[bool, typer.Option("--explain", help="LLM harmony explanation")] = False,
    explain_lang: Annotated[str | None, typer.Option(help="Explanation language, e.g. zh")
                            ] = None,
    refresh: Annotated[bool, typer.Option("--refresh", help="Ignore cached stage outputs")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Transcribe INPUT into chords.lab, melody.mid, score.musicxml (+pdf) and analysis.json."""
    _setup_logging(verbose)
    cfg = PipelineConfig.from_toml(config) if config else PipelineConfig()

    # CLI flags override the config file. model_validate re-checks every value.
    data = cfg.model_dump()
    overrides = {
        ("separate", "backend"): "passthrough" if no_separate else separator,
        ("rhythm", "backend"): rhythm,
        ("chords", "backend"): chords,
        ("chords", "vocabulary"): vocab,
        ("melody", "backend"): melody,
        ("melody", "source"): melody_source,
        ("score", "instrument"): instrument,
        ("extract", "max_duration_s"): max_duration,
        ("extract", "start_s"): start,
        ("extract", "audio_stream"): audio_stream,
        ("score", "pdf"): False if no_pdf else None,
    }
    for (section, name), value in overrides.items():
        if value is not None:
            data[section][name] = value
    if device:
        data["device"] = device
    if agent or explain:
        data["agent"]["enabled"] = True
    if explain:
        data["agent"]["explain"] = True
    if explain_lang:
        data["agent"]["explain_language"] = explain_lang
    if routing:
        data["agent"]["routing"] = routing
    if llm_provider:
        data["agent"]["llm"]["provider"] = llm_provider
        if llm_provider in ("heuristic", "replay") and not config:
            # Name the actual "model" so traces and ledgers don't show a Claude model that
            # never ran (span "chat heuristic", not "chat claude-haiku-5-5").
            for tier in ("cheap", "strong"):
                data["agent"]["llm"][tier]["models"] = [llm_provider]
    cfg = PipelineConfig.model_validate(data)

    from chordscribe.pipeline.runner import run_pipeline

    try:
        result = run_pipeline(input, cfg, out_dir=out, force=refresh)
    except StageError as e:
        typer.secho(f"Error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e

    _print_summary(result, out)


def _print_summary(r: AnalysisResult, out: Path) -> None:
    chords = [s.label for s in r.chords.segments if s.label != "N"]
    low = [s for s in r.chords.segments if s.label != "N" and s.confidence < 0.5]
    typer.echo("")
    typer.echo(f"  Key        {r.key.label}  (confidence {r.key.confidence:.2f})")
    typer.echo(f"  Tempo      {r.beats.tempo_bpm:.1f} BPM, {r.beats.time_signature}  "
               f"({len(r.beats.beats)} beats, {r.beats.backend})")
    typer.echo(f"  Chords     {len(chords)} segments, {len(low)} low-confidence  "
               f"[{' '.join(chords[:12])}{' ...' if len(chords) > 12 else ''}]")
    typer.echo(f"  Melody     {len(r.melody.notes)} notes ({r.melody.backend})")
    if r.review is not None:
        applied = [c for c in r.review.corrections if c.applied]
        u = r.review.usage
        cost = "unknown" if u.cost_usd is None else f"${u.cost_usd:.4f}"
        typer.echo(f"  Review     {r.review.flagged_segments} flagged, {len(applied)} corrected "
                   f"({u.provider}, {u.calls} calls, {cost}"
                   f"{', escalated' if r.review.escalated else ''})")
        for c in applied[:8]:
            where = f"{c.start:6.1f}s " if c.start is not None else "  key   "
            typer.echo(f"             {where}{c.before} -> {c.after}: {c.rationale}")
    if r.harmony is not None and r.harmony.patterns:
        pats = ", ".join(sorted({p.digits for p in r.harmony.patterns}))
        typer.echo(f"  Harmony    patterns {pats}; {len(r.harmony.borrowed)} borrowed, "
                   f"{len(r.harmony.secondary_dominants)} secondary dominants")
    hits = sum(s.cache_hit for s in r.report.stages)
    total = sum(s.duration_s for s in r.report.stages)
    typer.echo(f"  Stages     {total:.1f}s total, {hits}/{len(r.report.stages)} cache hits, "
               f"device {r.report.device}")
    typer.echo(f"  Outputs    {out.resolve()}")


@app.command("demo-audio")
def demo_audio(
    path: Annotated[Path, typer.Argument(help="Where to write the WAV")] = Path(
        "data/audio/demo_synth.wav"),
    lab: Annotated[bool, typer.Option(help="Also write the ground-truth .lab next to it")] = True,
) -> None:
    """Render a synthetic I-V-vi-IV song with exact ground truth (royalty-free test input)."""
    import soundfile as sf

    from chordscribe.synth import DEMO_SONG, render

    path.parent.mkdir(parents=True, exist_ok=True)
    y, truth = render(DEMO_SONG, sr=44100)
    sf.write(str(path), y, 44100, subtype="FLOAT")
    typer.echo(f"Wrote {path} ({len(y) / 44100:.1f}s, {truth.tempo_bpm:.0f} BPM, {truth.key})")
    if lab:
        lab_path = path.with_suffix(".truth.lab")
        lab_path.write_text("".join(f"{s:.4f}\t{e:.4f}\t{lbl}\n" for s, e, lbl in truth.chords),
                            encoding="utf-8", newline="\n")
        typer.echo(f"Wrote {lab_path}")


@app.command()
def annotate(
    score: Annotated[Path, typer.Argument(exists=True, dir_okay=False,
                                          help="MusicXML (.musicxml/.mxl/.xml) score")],
    item_id: Annotated[str | None, typer.Option("--id", help="Item id (default: from filename)")
                       ] = None,
    melody_part: Annotated[str | None, typer.Option(
        help="Melody part: name substring or 1-based index (default: transposing part)")] = None,
    harmony_part: Annotated[str | None, typer.Option(
        help="Harmony part for chord inference (default: piano/keyboard part)")] = None,
    chords_from: Annotated[str, typer.Option(help="auto | symbols | piano")] = "auto",
    chord_window: Annotated[str, typer.Option(help="beat | half_bar")] = "beat",
    audio: Annotated[Path | None, typer.Option(
        exists=True, dir_okay=False, help="Recording to align the labels to (audio or video)")
    ] = None,
    audio_stream: Annotated[int | None, typer.Option(
        help="0-based audio stream of a multi-track recording")] = None,
    align: Annotated[str, typer.Option(
        help="auto | score | fixed | beats | dtw (auto: fixed if --bpm else dtw)")] = "auto",
    bpm: Annotated[float | None, typer.Option(help="Metronome BPM for --align fixed")] = None,
    offset: Annotated[float | None, typer.Option(
        help="Seconds at which bar 1 beat 1 sounds (fixed/beats alignment)")] = None,
    refine: Annotated[str, typer.Option(
        help="dtw only: snap beats to a beat tracker: librosa | madmom | none")] = "librosa",
    render: Annotated[Path | None, typer.Option(
        help="Synthesize the score to this WAV and label it (perfectly aligned baseline)")
    ] = None,
    renderer: Annotated[str, typer.Option(help="additive | musescore")] = "additive",
    difficulty: Annotated[str | None, typer.Option(help="synthetic | solo | full_mix")] = None,
    genre: Annotated[str | None, typer.Option()] = None,
    license: Annotated[str, typer.Option(
        help="public-domain | original | copyrighted (copyrighted: melody stays local)")
    ] = "copyrighted",
    label_quality: Annotated[str, typer.Option(
        help="gold (official score / verified) | silver (fan transcription, unreviewed)")
    ] = "gold",
    tag: Annotated[list[str] | None, typer.Option(help="Extra tag (repeatable)")] = None,
    out: Annotated[Path, typer.Option(help="Annotations root")] = Path("data/annotations"),
    check_audio: Annotated[bool, typer.Option(
        "--check-audio", help="Write recording + beat clicks + chord roots to data/audio/")
    ] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Turn a score (+ optional recording) into a ground-truth item in data/annotations/."""
    _setup_logging(verbose)
    from chordscribe.annotations.annotate import AnnotateOptions
    from chordscribe.annotations.annotate import annotate as run_annotate

    opts = AnnotateOptions(
        item_id=item_id, melody_part=melody_part, harmony_part=harmony_part,
        chords_from=chords_from, chord_window=chord_window,  # type: ignore[arg-type]
        audio=audio, audio_stream=audio_stream, align=align,  # type: ignore[arg-type]
        bpm=bpm, offset_s=offset, refine=refine,  # type: ignore[arg-type]
        render=render, renderer=renderer,  # type: ignore[arg-type]
        difficulty=difficulty, genre=genre, license=license,  # type: ignore[arg-type]
        label_quality=label_quality,  # type: ignore[arg-type]
        out_root=out, check_audio=check_audio, extra_tags=tag or [],
    )
    try:
        item, item_dir = run_annotate(score, opts)
    except (ValueError, StageError) as e:
        typer.secho(f"Error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e

    inferred = [c for c in item.chords if c.source == "inferred"]
    review = [c for c in inferred if c.confidence < 0.3 and c.label != "N"]
    q = f"{item.alignment.quality:.2f}" if item.alignment.quality is not None else "n/a"
    typer.echo("")
    typer.echo(f"  Item       {item.id}  ({item.tags.difficulty}, {item.tags.license}, "
               f"{item.tags.label_quality})")
    typer.echo(f"  Parts      melody={item.melody_part!r}  harmony={item.harmony_part!r}")
    typer.echo(f"  Key        {item.key_label} ({item.key_source}),  {item.time_signature}, "
               f"{item.tempo_bpm:.0f} BPM")
    typer.echo(f"  Chords     {len(item.chords)} ({item.chord_provenance}); "
               f"{len(review)} inferred chords to review (confidence < 0.3)")
    for c in review[:10]:
        typer.echo(f"               {c.start:7.2f}s  {c.label:10s} conf {c.confidence:.2f}")
    typer.echo(f"  Beats      {len(item.beats)};  alignment {item.alignment.method} "
               f"(quality {q})")
    typer.echo(f"  Written    {item_dir}")


@app.command()
def prompts(
    lock: Annotated[bool, typer.Option("--lock", help="Write prompts.lock.json")] = False,
) -> None:
    """List versioned prompts and check them against prompts.lock.json (ADR-035)."""
    from chordscribe.llm.prompts import all_prompts, lock_problems, write_lock

    if lock:
        write_lock()
    for p in all_prompts().values():
        typer.echo(f"{p.ref:42s} {p.description}")
    problems = lock_problems()
    for msg in problems:
        typer.secho(f"  ! {msg}", fg=typer.colors.YELLOW)
    raise typer.Exit(1 if problems else 0)


@app.command("agent-tool")
def agent_tool(
    context: Annotated[Path, typer.Argument(exists=True, help="*.context.json from a replay "
                                                                "request")],
    tool: Annotated[str, typer.Argument(help="Tool name, e.g. segment_profile")],
    args: Annotated[str, typer.Argument(help="JSON arguments")] = "{}",
) -> None:
    """Run one review-agent evidence tool for an external agent (replay simulation)."""
    import json as _json

    from chordscribe.agent.tools import ToolContext
    from chordscribe.config import ChordConfig
    from chordscribe.pipeline.base import Storage
    from chordscribe.pipeline.models import ReviewInput

    data = _json.loads(context.read_text(encoding="utf-8"))
    ctx = ToolContext(storage=Storage(Path(data["cache_dir"])),
                      inp=ReviewInput.model_validate(data["review_input"]),
                      chord_config=ChordConfig.model_validate(data["chord_config"]))
    out, is_error = ctx.execute(tool, _json.loads(args))
    typer.echo(("ERROR " if is_error else "") + out)
    raise typer.Exit(1 if is_error else 0)


# Phase 3 commands live with the eval code.
from chordscribe.evals.cli import register as _register_eval  # noqa: E402

_register_eval(app)


if __name__ == "__main__":
    app()
