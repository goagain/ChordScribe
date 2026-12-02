import { describe, expect, it } from "vitest";
import { displayLabel, formatTime, labelAt, mismatches, parseHarte, sameMajMin } from "./timeline";
import type { Segment } from "../api";

describe("parseHarte", () => {
  it("reads roots, accidentals and the minor family", () => {
    expect(parseHarte("C")).toMatchObject({ root: 0, minor: false });
    expect(parseHarte("F#:min7/b7")).toMatchObject({ root: 6, minor: true, quality: "min7" });
    expect(parseHarte("Bb:hdim7")).toMatchObject({ root: 10, minor: true });
    expect(parseHarte("N").root).toBeNull();
  });
});

describe("sameMajMin", () => {
  it("compares root and major/minor, ignoring sevenths and inversions", () => {
    expect(sameMajMin("G:7", "G")).toBe(true);
    expect(sameMajMin("C/3", "C")).toBe(true);
    expect(sameMajMin("A:min", "C")).toBe(false);
    expect(sameMajMin("C#", "Db")).toBe(true);
    expect(sameMajMin("N", "N")).toBe(true);
  });
});

describe("mismatches", () => {
  it("finds the stretches where the prediction disagrees with the reference", () => {
    const ref: Segment[] = [[0, 2, "C"], [2, 4, "G"], [4, 6, "A:min"]];
    const pred: Segment[] = [[0, 3, "C"], [3, 6, "A:min"]];
    expect(mismatches(pred, ref)).toEqual([[2, 4, "G→C"]]);
    expect(labelAt(pred, 3.5)).toBe("A:min");
  });
});

describe("formatting", () => {
  it("formats labels and times", () => {
    expect(displayLabel("Bb:min7")).toBe("B♭m7");
    expect(displayLabel("N")).toBe("N.C.");
    expect(formatTime(75.25)).toBe("1:15.3");
  });
});
