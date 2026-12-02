// Pure helpers for the chord timeline (unit-tested in timeline.test.ts).
import type { Segment } from "../api";

const NOTE_PC: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
const MINORISH = new Set(["min", "min7", "min6", "minmaj7", "min9", "dim", "dim7", "hdim7"]);

export interface ParsedChord { root: number | null; minor: boolean; quality: string }

/** Minimal Harte parse: root pitch class and major/minor family (enough for display). */
export function parseHarte(label: string): ParsedChord {
  if (label === "N" || label === "X" || label === "") return { root: null, minor: false, quality: label };
  const [body] = label.split("/");
  const [rootName, quality = "maj"] = body.split(":");
  let pc = NOTE_PC[rootName[0]?.toUpperCase()] ?? 0;
  for (const ch of rootName.slice(1)) pc += ch === "#" ? 1 : ch === "b" ? -1 : 0;
  const q = quality.split("(")[0] || "maj";
  return { root: ((pc % 12) + 12) % 12, minor: MINORISH.has(q), quality: q };
}

/** majmin equivalence used for highlighting (the real metrics come from mir_eval). */
export function sameMajMin(a: string, b: string): boolean {
  const x = parseHarte(a), y = parseHarte(b);
  if (x.root === null || y.root === null) return x.root === y.root;
  return x.root === y.root && x.minor === y.minor;
}

export function labelAt(segments: Segment[] | null | undefined, t: number): string | null {
  if (!segments) return null;
  const s = segments.find(([start, end]) => start <= t && t < end);
  return s ? s[2] : null;
}

/** Spans of `pred` whose label disagrees (majmin) with the reference at their midpoint. */
export function mismatches(pred: Segment[], ref: Segment[]): Segment[] {
  const out: Segment[] = [];
  const cuts = [...new Set([...pred, ...ref].flatMap(([s, e]) => [s, e]))].sort((a, b) => a - b);
  for (let i = 0; i < cuts.length - 1; i++) {
    const mid = (cuts[i] + cuts[i + 1]) / 2;
    const p = labelAt(pred, mid), r = labelAt(ref, mid);
    if (p !== null && r !== null && !sameMajMin(p, r)) {
      const last = out[out.length - 1];
      if (last && Math.abs(last[1] - cuts[i]) < 1e-6) last[1] = cuts[i + 1];
      else out.push([cuts[i], cuts[i + 1], `${r}→${p}`]);
    }
  }
  return out;
}

/** Colour by root (12 hues); minor chords darker; N grey. */
export function chordColor(label: string): string {
  const c = parseHarte(label);
  if (c.root === null) return "#d4d4d8";
  const hue = (c.root * 30 + 210) % 360;
  return c.minor ? `hsl(${hue} 45% 62%)` : `hsl(${hue} 60% 74%)`;
}

/** "Bb:min7/b7" -> "B♭m7/♭7" style short display label. */
export function displayLabel(label: string): string {
  if (label === "N") return "N.C.";
  const [body, bass] = label.split("/");
  const [root, q = "maj"] = body.split(":");
  const short: Record<string, string> = { maj: "", min: "m", "7": "7", maj7: "maj7", min7: "m7",
    dim: "°", dim7: "°7", hdim7: "ø7", aug: "+", sus2: "sus2", sus4: "sus4" };
  const quality = short[q.split("(")[0]] ?? q;
  return `${root.replace("b", "♭").replace("#", "♯")}${quality}${bass ? `/${bass}` : ""}`;
}

export function formatTime(t: number): string {
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
}

export function fmt(x: number | null | undefined, digits = 3): string {
  return x === null || x === undefined ? "–" : x.toFixed(digits);
}
