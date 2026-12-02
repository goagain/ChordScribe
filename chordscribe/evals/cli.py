"""CLI commands for Phase 3: `eval`, `eval-compare`, `eval-history`, `synth-dataset`."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Annotated

import typer

DEFAULT_DATASET = Path("data/annotations")
DEFAULT_BASELINE = Path("data/evals/baseline.json")
DEFAULT_POLICY = Path("data/evals/gate.toml")
DEFAULT_HISTORY = Path("data/evals/history.sqlite")
DEFAULT_OUT = Path("out/evals")

log = logging.getLogger("chordscribe.evals")


def eval_cmd(
    dataset: Annotated[Path, typer.Option(help="Annotations root")] = DEFAULT_DATASET,
    config: Annotated[Path | None, typer.Option(help="Pipeline config TOML")] = None,
    name: Annotated[str, typer.Option(help="Run name (e.g. 'baseline', 'llm-correction')")
                    ] = "eval",
    max_duration: Annotated[float, typer.Option(
        help="Seconds of each recording to evaluate (labels are clipped to it)")] = 90.0,
    audio_dir: Annotated[list[Path] | None, typer.Option(
        help="Where to look for item audio (repeatable). Default: data/audio")] = None,
    portable: Annotated[bool, typer.Option(
        "--portable", help="Only items whose audio can be regenerated (what CI evaluates)")
    ] = False,
    gate: Annotated[bool, typer.Option("--gate", help="Compare with the baseline; exit 1 on fail")
                    ] = False,
    baseline: Annotated[Path, typer.Option(help="Baseline run JSON")] = DEFAULT_BASELINE,
    policy: Annotated[Path, typer.Option(help="Gate policy TOML")] = DEFAULT_POLICY,
    allow_config_change: Annotated[bool, typer.Option("--allow-config-change")] = False,
    update_baseline: Annotated[bool, typer.Option(
        "--update-baseline", help="Write this run as the new baseline (commit it in a PR)")
    ] = False,
    metamorphic: Annotated[str | None, typer.Option(
        help="Transposition consistency check, e.g. '-2,3' semitones")] = None,
    out: Annotated[Path, typer.Option(help="Report directory")] = DEFAULT_OUT,
    history: Annotated[Path, typer.Option(help="SQLite run history")] = DEFAULT_HISTORY,
    refresh: Annotated[bool, typer.Option("--refresh", help="Ignore cached stage outputs")
                       ] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Run the pipeline on every annotated item, score it, report, optionally gate."""
    from chordscribe.cli import _setup_logging
    from chordscribe.config import PipelineConfig
    from chordscribe.evals.dataset import load_dataset
    from chordscribe.evals.gate import ConfigMismatch, GatePolicy, compare
    from chordscribe.evals.report import gate_markdown, run_markdown
    from chordscribe.evals.runner import load_run_json, run_eval, save_run_json
    from chordscribe.evals.store import connect, save_run

    _setup_logging(verbose)
    logging.getLogger("chordscribe").setLevel(logging.INFO if verbose else logging.WARNING)
    log.setLevel(logging.INFO)
    cfg = PipelineConfig.from_toml(config) if config else PipelineConfig()

    items = load_dataset(dataset, audio_dir or [Path("data/audio")], cfg.cache_dir, portable)
    run = run_eval(items, cfg, name, max_duration, portable, force=refresh)

    if metamorphic:
        from chordscribe.evals.metamorphic import transposition_consistency

        shifts = [int(s) for s in metamorphic.split(",") if s.strip()]
        by_id = {ei.item.id: ei for ei in items}
        new_items = []
        for r in run.items:
            ei = by_id[r.id]
            if r.skipped is None and ei.audio_path is not None:
                data = cfg.model_dump()
                data["extract"]["max_duration_s"] = max_duration
                data["extract"]["audio_stream"] = None if ei.regenerated else (
                    ei.item.audio.audio_stream if ei.item.audio else None)
                res = transposition_consistency(ei.audio_path,
                                                PipelineConfig.model_validate(data), shifts)
                r = r.model_copy(update={"extra": {**r.extra, "metamorphic": res}})
            new_items.append(r)
        run = run.model_copy(update={"items": new_items})

    run_dir = out / run.run_id
    save_run_json(run, run_dir / "report.json")
    md = run_markdown(run)
    with connect(history) as conn:
        save_run(conn, run)

    exit_code = 0
    if gate:
        if not baseline.exists():
            typer.secho(f"No baseline at {baseline}; create one with --update-baseline",
                        fg=typer.colors.RED, err=True)
            raise typer.Exit(2)
        base = load_run_json(baseline)
        pol = GatePolicy.from_toml(policy) if policy.exists() else GatePolicy()
        try:
            result = compare(run, base, pol, allow_config_change)
        except ConfigMismatch as e:
            typer.secho(f"Error: {e}", fg=typer.colors.RED, err=True)
            raise typer.Exit(2) from e
        gmd = gate_markdown(result, run, base)
        md = gmd + "\n" + md
        (run_dir / "gate.json").write_text(result.model_dump_json(indent=2),
            encoding="utf-8", newline="\n")
        exit_code = 0 if result.passed else 1
        summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_file:   # GitHub Actions job summary
            with open(summary_file, "a", encoding="utf-8") as f:
                f.write(md)

    (run_dir / "report.md").write_text(md, encoding="utf-8", newline="\n")
    if update_baseline:
        from chordscribe.evals.runner import for_baseline

        save_run_json(for_baseline(run), baseline)
        typer.echo(f"Baseline updated: {baseline} (commit it with the change that justifies it)")

    typer.echo(md)
    typer.echo(f"Report: {run_dir / 'report.md'}")
    raise typer.Exit(exit_code)


def compare_cmd(
    run_a: Annotated[Path, typer.Argument(help="Reference run JSON (e.g. pipeline only)")],
    run_b: Annotated[Path, typer.Argument(help="Candidate run JSON (e.g. + LLM correction)")],
    policy: Annotated[Path, typer.Option(help="Gate policy TOML (metrics, thresholds)")
                      ] = DEFAULT_POLICY,
    all_items: Annotated[bool, typer.Option(
        "--all-items", help="Include silver items (ablations may use them)")] = False,
) -> None:
    """Paired comparison of two runs — ablations (Phase 4: pipeline vs pipeline + LLM)."""
    from chordscribe.evals.gate import GatePolicy, compare
    from chordscribe.evals.report import gate_markdown
    from chordscribe.evals.runner import load_run_json

    a, b = load_run_json(run_a), load_run_json(run_b)
    pol = GatePolicy.from_toml(policy) if policy.exists() else GatePolicy()
    if all_items:
        pol = pol.model_copy(update={"label_quality": ["gold", "silver"]})
    result = compare(b, a, pol, allow_config_change=True)
    typer.echo(gate_markdown(result, b, a).replace("Release gate", "Comparison"))


def history_cmd(
    history: Annotated[Path, typer.Option(help="SQLite run history")] = DEFAULT_HISTORY,
    limit: int = 20,
) -> None:
    """List recent eval runs."""
    from chordscribe.evals.store import connect, list_runs

    with connect(history) as conn:
        for run_id, name, created, sha, chash, dhash in list_runs(conn, limit):
            typer.echo(f"{run_id}  {name:16s} {created[:19]}  git {str(sha)[:8]:8s} "
                       f"config {chash} dataset {dhash}")


def synth_dataset_cmd(
    out: Annotated[Path, typer.Option(help="Annotations root")] = DEFAULT_DATASET,
    audio_dir: Annotated[Path, typer.Option(help="Where to write the WAVs (gitignored)")
                         ] = Path("data/audio"),
) -> None:
    """(Re)generate the synthetic eval suite: audio + exact ground-truth items."""
    from chordscribe.evals.synthetic_suite import write_suite

    for d in write_suite(out, audio_dir):
        typer.echo(f"wrote {d}")


def register(app: typer.Typer) -> None:
    app.command("eval")(eval_cmd)
    app.command("eval-compare")(compare_cmd)
    app.command("eval-history")(history_cmd)
    app.command("synth-dataset")(synth_dataset_cmd)
