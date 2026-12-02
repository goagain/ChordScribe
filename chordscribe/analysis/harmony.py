"""Deterministic harmonic analysis (ADR-037): numerals, patterns, colour chords, key changes."""

from __future__ import annotations

import numpy as np

from chordscribe.pipeline.key import estimate_key
from chordscribe.pipeline.models import (
    ChordSequence,
    HarmonyReport,
    KeyEstimate,
    KeyRegion,
    PatternMatch,
    RomanChord,
)
from chordscribe.theory import Chord, key_tonic_name
from chordscribe.theory.roman import is_diatonic, roman_numeral, scale_digit

# (digits, name), longest first so a long pattern isn't reported again as its parts.
PATTERNS: list[tuple[str, str]] = [
    ("15634125", "Canon (卡农进行) I–V–vi–iii–IV–I–IV–V"),
    ("4536251", "4536251 (王道进行延伸) IV–V–iii–vi–ii–V–I"),
    ("4536", "Royal road (王道进行) IV–V–iii–vi"),
    ("1564", "Axis I–V–vi–IV"),
    ("6415", "vi–IV–I–V"),
    ("1645", "50s / doo-wop I–vi–IV–V"),
    ("6543", "Descending 6–5–4–3"),
    ("251", "ii–V–I"),
]
BORROWED_IN_MAJOR = {"bIII", "bVI", "bVII", "iv", "ii°", "bII"}
MOD_WINDOW_S = 12.0
MOD_HOP_S = 4.0
MOD_MIN_WINDOWS = 2
MOD_MIN_MARGIN = 0.05


def _base_numeral(roman: str) -> str:
    """'bVII7' -> 'bVII', 'ii°7' -> 'ii°', 'V65' -> 'V'."""
    out = ""
    for ch in roman:
        if ch.isalpha() and ch.upper() in "IV" or ch in "b#°":
            out += ch
        elif out:
            break
    return out


def find_patterns(chords: list[RomanChord]) -> list[PatternMatch]:
    tokens: list[tuple[str, float, float]] = []      # deduplicated (digit, start, end)
    for c in chords:
        if c.degree == "0":
            continue
        if tokens and tokens[-1][0] == c.degree:
            tokens[-1] = (c.degree, tokens[-1][1], c.end)
        else:
            tokens.append((c.degree, c.start, c.end))
    digits = [t[0] for t in tokens]
    covered: set[int] = set()
    found: list[PatternMatch] = []
    for pattern, name in PATTERNS:
        p = list(pattern)
        for i in range(len(digits) - len(p) + 1):
            span = set(range(i, i + len(p)))
            if digits[i:i + len(p)] == p and not span <= covered:
                found.append(PatternMatch(name=name, digits=pattern, start=tokens[i][1],
                                          end=tokens[i + len(p) - 1][2]))
                covered |= span
    return sorted(found, key=lambda m: m.start)


def find_modulations(chords: ChordSequence, key: KeyEstimate) -> list[KeyRegion]:
    """Windows whose chord pitch content clearly fits another key than the global one."""
    segs = [(s.start, s.end, Chord.parse(s.label)) for s in chords.segments if s.label != "N"]
    if not segs:
        return []
    end = segs[-1][1]
    windows: list[tuple[float, float, str, float]] = []
    t = segs[0][0]
    while t < end:
        w_end = t + MOD_WINDOW_S
        profile = np.zeros(12)
        for s, e, c in segs:
            overlap = min(e, w_end) - max(s, t)
            if overlap > 0:
                for pc in c.pitch_classes:
                    profile[pc] += overlap
        if profile.sum() > 0:
            tonic, mode, scores, _ = estimate_key(profile)
            label = f"{key_tonic_name(tonic, mode)} {mode}"
            ranked = sorted(scores.values(), reverse=True)
            windows.append((t, min(w_end, end), label, ranked[0] - ranked[1]))
        t += MOD_HOP_S
    global_label = key.label
    regions: list[KeyRegion] = []
    run: list[tuple[float, float, str, float]] = []
    for w in [*windows, (0.0, 0.0, global_label, 0.0)]:          # sentinel flushes the run
        different = w[2] != global_label and w[3] >= MOD_MIN_MARGIN
        if run and (not different or w[2] != run[-1][2]):
            if len(run) >= MOD_MIN_WINDOWS:
                regions.append(KeyRegion(start=round(run[0][0], 3), end=round(run[-1][1], 3),
                                         key=run[0][2],
                                         strength=round(float(np.mean([r[3] for r in run])),
                                                        4)))
            run = []
        if different:
            run.append(w)
    return regions


def analyze(chords: ChordSequence, key: KeyEstimate) -> HarmonyReport:
    romans: list[RomanChord] = []
    for s in chords.segments:
        chord = Chord.parse(s.label)
        romans.append(RomanChord(start=s.start, end=s.end, label=s.label,
                                 roman=roman_numeral(chord, key.tonic_pc, key.mode),
                                 degree=scale_digit(chord, key.tonic_pc, key.mode)))
    borrowed: list[int] = []
    secondary: list[int] = []
    for i, rc in enumerate(romans):
        chord = Chord.parse(rc.label)
        if chord.is_no_chord:
            continue
        if key.mode == "major" and _base_numeral(rc.roman) in BORROWED_IN_MAJOR:
            borrowed.append(i)
            romans[i] = rc.model_copy(update={"function": "borrowed"})
            continue
        nxt = next((Chord.parse(r.label) for r in romans[i + 1:] if r.label != "N"), None)
        is_dominant_shape = chord.quality in ("maj", "7") and chord.bass == 0
        if (nxt is not None and nxt.root is not None and chord.root is not None
                and is_dominant_shape
                and (chord.root - nxt.root) % 12 == 7
                and not is_diatonic(chord, key.tonic_pc, key.mode)
                and nxt.root != key.tonic_pc):
            target = _base_numeral(roman_numeral(nxt, key.tonic_pc, key.mode))
            secondary.append(i)
            romans[i] = rc.model_copy(update={"function": f"V/{target}"})
    return HarmonyReport(key=key.label, chords=romans, patterns=find_patterns(romans),
                         borrowed=borrowed, secondary_dominants=secondary,
                         modulations=find_modulations(chords, key))


def harmony_markdown(report: HarmonyReport) -> str:
    lines = [f"# Harmony report — {report.key}", ""]
    if report.explanation:
        lines += [report.explanation, ""]
    lines += ["| time | chord | roman | degree | note |", "|---|---|---|---|---|"]
    for c in report.chords:
        lines.append(f"| {c.start:6.1f} | {c.label} | {c.roman} | {c.degree} | "
                     f"{c.function or ''} |")
    if report.patterns:
        lines += ["", "## Progression patterns", ""]
        lines += [f"- **{p.digits}** {p.name}: {p.start:.1f}–{p.end:.1f} s"
                  for p in report.patterns]
    if report.modulations:
        lines += ["", "## Possible key changes", ""]
        lines += [f"- {m.start:.1f}–{m.end:.1f} s: {m.key} (strength {m.strength:.2f})"
                  for m in report.modulations]
    return "\n".join(lines) + "\n"
