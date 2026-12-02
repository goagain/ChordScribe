"""Read/write .lab chord files and beats.txt."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

Segment = tuple[float, float, str]


def fill_gaps(segments: Sequence[Segment], end: float | None = None,
              start: float = 0.0, tol: float = 1e-3) -> list[Segment]:
    """Sort, merge equal neighbours, and fill holes (and lead-in / tail) with N."""
    out: list[Segment] = []
    cursor = start
    for s, e, lab in sorted(segments):
        if e <= s:
            continue
        if s > cursor + tol:
            out.append((cursor, s, "N"))
        s = max(s, cursor)
        if out and out[-1][2] == lab and abs(out[-1][1] - s) <= tol:
            out[-1] = (out[-1][0], e, lab)
        elif e > s:
            out.append((s, e, lab))
        cursor = max(cursor, e)
    if end is not None and end > cursor + tol:
        out.append((cursor, end, "N"))
    return out


def write_lab(segments: Sequence[Segment], path: Path, end: float | None = None) -> None:
    rows = fill_gaps(segments, end)
    path.write_text("".join(f"{s:.4f}\t{e:.4f}\t{lab}\n" for s, e, lab in rows),
                    encoding="utf-8", newline="\n")


def read_lab(path: Path) -> list[Segment]:
    out: list[Segment] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 3 and not line.lstrip().startswith("#"):
            out.append((float(parts[0]), float(parts[1]), parts[2]))
    return out


def write_beats(times: Sequence[float], positions: Sequence[int], path: Path) -> None:
    path.write_text("".join(f"{t:.4f}\t{p}\n" for t, p in zip(times, positions, strict=True)),
                    encoding="utf-8", newline="\n")


def read_beats(path: Path) -> tuple[list[float], list[int]]:
    times, positions = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts:
            times.append(float(parts[0]))
            positions.append(int(parts[1]) if len(parts) > 1 else 0)
    return times, positions
