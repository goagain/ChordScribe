"""Markdown reports for eval runs and gate results (JSON is the EvalRun model itself)."""

from __future__ import annotations

from chordscribe.evals.gate import GateResult
from chordscribe.evals.metrics import ALL_METRICS
from chordscribe.evals.runner import EvalRun
from chordscribe.evals.stats import Stat

SHORT = {
    "chord_root": "root", "chord_majmin": "majmin", "chord_majmin_inv": "majmin+inv",
    "chord_sevenths": "7ths", "chord_sevenths_inv": "7ths+inv", "chord_segmentation": "seg",
    "key_weighted": "key (w)", "key_exact": "key", "beat_f": "beat F", "downbeat_f": "dbeat F",
    "melody_onset_f1": "mel on", "melody_onset_offset_f1": "mel on+off",
}
_ICON = {"pass": "✅ pass", "improved": "🟢 improved", "warn": "⚠️ warn", "fail": "❌ FAIL",
         "n/a": "– n/a"}


def _fmt(s: Stat | None) -> str:
    if s is None:
        return "–"
    if s.n == 1:
        return f"{s.mean:.3f}"
    return f"{s.mean:.3f} [{s.lo:.2f}, {s.hi:.2f}]"


def _v(x: float | None) -> str:
    return "–" if x is None else f"{x:.3f}"


def run_markdown(run: EvalRun) -> str:
    done = [r for r in run.items if r.skipped is None]
    lines = [
        f"# Eval run `{run.name}` — {run.run_id}",
        "",
        f"- git: `{run.git_sha[:10] if run.git_sha else 'no commit'}`"
        f"{' (dirty)' if run.git_dirty else ''} · config `{run.config_hash}` · dataset "
        f"`{run.dataset_hash}` · {'portable' if run.portable else 'local'} · window "
        f"{run.max_duration_s:.0f} s",
        f"- items: {len(done)} evaluated, {len(run.items) - len(done)} skipped",
        "- values: macro mean over items, [95% bootstrap interval]",
        "",
        "## Summary by slice",
        "",
    ]
    shown = [m for m in ALL_METRICS if m != "chord_segmentation"]
    lines.append("| slice | n | " + " | ".join(SHORT[m] for m in shown) + " |")
    lines.append("|---|---|" + "---|" * len(shown))
    for name, stats in run.summary.items():
        n = max((s.n for s in stats.values() if s is not None), default=0)
        lines.append(f"| {name} | {n} | " + " | ".join(_fmt(stats.get(m)) for m in shown) + " |")

    lines += ["", "## Items", "",
              "| item | difficulty | quality | " + " | ".join(SHORT[m] for m in shown)
              + " | time |",
              "|---|---|---|" + "---|" * (len(shown) + 1)]
    for r in done:
        lines.append(f"| {r.id}{' (regen)' if r.regenerated else ''} | "
                     f"{r.tags.get('difficulty')} | {r.tags.get('label_quality')} | "
                     + " | ".join(_v(r.metrics.get(m)) for m in shown)
                     + f" | {r.runtime_s or 0:.1f}s |")
    skipped = [r for r in run.items if r.skipped]
    if skipped:
        lines += ["", "## Skipped", ""] + [f"- `{r.id}`: {r.skipped}" for r in skipped]
    reviewed = [r for r in done if r.extra.get("review")]
    if reviewed:
        tot = {k: sum((r.extra["review"].get(k) or 0.0) for r in reviewed)
               for k in ("corrections_applied", "corrections_fixed", "corrections_broke",
                         "llm_calls", "llm_cost_usd")}
        costs_known = all(r.extra["review"].get("llm_cost_usd") is not None for r in reviewed)
        judged = tot["corrections_fixed"] + tot["corrections_broke"]
        precision = f"{tot['corrections_fixed'] / judged:.2f}" if judged else "–"

        def avg(values: list[float | None]) -> str:
            known = [v for v in values if v is not None]
            return f"{sum(known) / len(known):.3f}" if known else "–"

        raw = avg([r.extra["review"].get("chord_majmin_raw") for r in reviewed])
        after = avg([r.metrics.get("chord_majmin") for r in reviewed])
        oracle = avg([r.extra["review"].get("chord_majmin_oracle") for r in reviewed])
        lines += ["", "## LLM review (ADR-036)", "",
                  f"- corrections applied: {tot['corrections_applied']:.0f} · fixed "
                  f"{tot['corrections_fixed']:.0f} · broke {tot['corrections_broke']:.0f} · "
                  f"precision {precision}",
                  f"- calls: {tot['llm_calls']:.0f} · cost: "
                  + (f"${tot['llm_cost_usd']:.4f}" if costs_known else "unknown"),
                  f"- majmin before review {raw} → after {after} · **oracle ceiling** {oracle}"
                  " (best candidate for every flagged segment)", "",
                  "| item | applied | fixed | broke | majmin raw | after | oracle | calls | "
                  "cost | escalated |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in reviewed:
            v = r.extra["review"]
            cost = "–" if v.get("llm_cost_usd") is None else f"${v['llm_cost_usd']:.4f}"
            lines.append(f"| {r.id} | {v['corrections_applied']:.0f} | "
                         f"{v['corrections_fixed']:.0f} | {v['corrections_broke']:.0f} | "
                         f"{_v(v.get('chord_majmin_raw'))} | {_v(r.metrics.get('chord_majmin'))}"
                         f" | {_v(v.get('chord_majmin_oracle'))} | {v['llm_calls']:.0f} | "
                         f"{cost} | {'yes' if v.get('escalated') else 'no'} |")
    meta = [r for r in done if r.extra.get("metamorphic")]
    if meta:
        lines += ["", "## Metamorphic: transposition consistency (no labels needed)", "",
                  "| item | shift | chord agreement (majmin) | key consistent |",
                  "|---|---|---|---|"]
        for r in meta:
            for m in r.extra["metamorphic"]:
                lines.append(f"| {r.id} | {m['semitones']:+d} | {_v(m['chord_agreement'])} | "
                             f"{'yes' if m['key_consistent'] else 'no'} |")
    return "\n".join(lines) + "\n"


def gate_markdown(gate: GateResult, current: EvalRun, baseline: EvalRun) -> str:
    head = "✅ **Release gate passed**" if gate.passed else "❌ **Release gate FAILED**"
    lines = [
        f"## {head}",
        "",
        f"Baseline `{baseline.run_id}` "
        f"({baseline.git_sha[:10] if baseline.git_sha else 'no commit'})"
        f" vs current `{current.run_id}` · {len(gate.compared_items)} gold items compared"
        f"{'' if gate.config_match else ' · ⚠️ config changed'}",
        "",
        "| metric | baseline | current | Δ mean [95% CI] | verdict |",
        "|---|---|---|---|---|",
    ]
    for v in gate.verdicts:
        d = v.delta
        delta = "–" if d is None else f"{d.mean:+.3f} [{d.lo:+.3f}, {d.hi:+.3f}] (n={d.n})"
        lines.append(f"| {SHORT.get(v.metric, v.metric)} | {_v(v.baseline)} | {_v(v.current)} | "
                     f"{delta} | {_ICON[v.verdict]} |")
    if gate.missing_items:
        lines += ["", f"⚠️ In baseline but not evaluated now: {', '.join(gate.missing_items)}"]
    if gate.new_items:
        lines += ["", f"New gold items (not in baseline): {', '.join(gate.new_items)}"]
    if not gate.compared_items:
        lines += ["", "❌ No gold items in common with the baseline — nothing was compared."]
    return "\n".join(lines) + "\n"
