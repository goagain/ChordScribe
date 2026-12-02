"""Harte chord labels (Harte et al., ISMIR 2005) — the format of .lab files and mir_eval.

Supported syntax: ``N``, ``X``, ``C``, ``C:min``, ``Bb:7/3``, ``F#:min7/b7``, ``C:maj(9)``,
``C:(3,5)``. Extensions in parentheses add degrees, ``*5`` removes one.
"""

from __future__ import annotations

from dataclasses import dataclass

from chordscribe.theory.pitch import name_to_pc, pc_to_name

# Quality shorthand -> intervals (semitones above root), root first.
QUALITY_INTERVALS: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "maj6": (0, 4, 7, 9),
    "min6": (0, 3, 7, 9),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "minmaj7": (0, 3, 7, 11),
    "dim7": (0, 3, 6, 9),
    "hdim7": (0, 3, 6, 10),
    "9": (0, 4, 7, 10, 2),
    "maj9": (0, 4, 7, 11, 2),
    "min9": (0, 3, 7, 10, 2),
}

_DEGREE_SEMITONES = {
    "1": 0, "b2": 1, "2": 2, "#2": 3, "b3": 3, "3": 4, "4": 5, "#4": 6, "b5": 6, "5": 7,
    "#5": 8, "b6": 8, "6": 9, "bb7": 9, "b7": 10, "7": 11, "b9": 1, "9": 2, "#9": 3,
    "11": 5, "#11": 6, "b13": 8, "13": 9,
}

# Lead-sheet / music21 figure suffix per quality.
_FIGURE_SUFFIX = {
    "maj": "", "min": "m", "dim": "dim", "aug": "+", "sus2": "sus2", "sus4": "sus4",
    "maj6": "6", "min6": "m6", "7": "7", "maj7": "maj7", "min7": "m7", "minmaj7": "mM7",
    "dim7": "dim7", "hdim7": "m7b5", "9": "9", "maj9": "maj9", "min9": "m9",
}


def _degree_to_semitones(degree: str) -> int:
    if degree not in _DEGREE_SEMITONES:
        raise ValueError(f"unsupported Harte degree: {degree!r}")
    return _DEGREE_SEMITONES[degree]


def _semitones_to_degree(semitones: int, quality: str) -> str:
    s = semitones % 12
    if s == 8:
        return "#5" if quality == "aug" else "b6"
    if s == 9:
        return "bb7" if quality == "dim7" else "6"
    return {0: "1", 1: "b2", 2: "2", 3: "b3", 4: "3", 5: "4", 6: "b5", 7: "5",
            10: "b7", 11: "7"}[s]


@dataclass(frozen=True)
class Chord:
    """A chord as root pitch class + quality + bass interval. ``root is None`` for N/X."""

    root: int | None
    quality: str = "maj"          # key of QUALITY_INTERVALS, or "N" / "X", or "custom"
    bass: int = 0                 # bass note as semitones above root (0 = root position)
    intervals: tuple[int, ...] = ()  # filled for every non-N chord

    # ---- construction -------------------------------------------------------------
    @classmethod
    def no_chord(cls) -> Chord:
        return cls(root=None, quality="N")

    @classmethod
    def from_parts(cls, root: int, quality: str, bass: int = 0) -> Chord:
        if quality not in QUALITY_INTERVALS:
            raise ValueError(f"unknown chord quality: {quality!r}")
        return cls(root=root % 12, quality=quality, bass=bass % 12,
                   intervals=QUALITY_INTERVALS[quality])

    @classmethod
    def parse(cls, label: str) -> Chord:
        label = label.strip()
        if label in ("N", ""):
            return cls.no_chord()
        if label == "X":
            return cls(root=None, quality="X")

        body, _, bass_part = label.partition("/")
        root_part, sep, qual_part = body.partition(":")
        root = name_to_pc(root_part)

        extras = ""
        if "(" in qual_part:
            qual_part, _, extras = qual_part.partition("(")
            extras = extras.rstrip(")")
        if not sep:
            quality = "maj"
        elif qual_part == "":
            quality = "custom"  # "C:(3,5)" — intervals given only by the list
        else:
            quality = qual_part
        if quality != "custom" and quality not in QUALITY_INTERVALS:
            raise ValueError(f"unknown chord quality in {label!r}")

        intervals = list(QUALITY_INTERVALS.get(quality, (0,)))
        for item in filter(None, (e.strip() for e in extras.split(","))):
            if item.startswith("*"):
                semis = _degree_to_semitones(item[1:])
                intervals = [i for i in intervals if i != semis]
            else:
                semis = _degree_to_semitones(item)
                if semis not in intervals:
                    intervals.append(semis)
        bass = _degree_to_semitones(bass_part) if bass_part else 0
        return cls(root=root, quality=quality, bass=bass, intervals=tuple(intervals))

    # ---- properties ---------------------------------------------------------------
    @property
    def is_no_chord(self) -> bool:
        return self.root is None

    @property
    def pitch_classes(self) -> frozenset[int]:
        if self.root is None:
            return frozenset()
        return frozenset((self.root + i) % 12 for i in self.intervals) | {self.bass_pc}

    @property
    def bass_pc(self) -> int:
        if self.root is None:
            raise ValueError("no-chord has no bass")
        return (self.root + self.bass) % 12

    # ---- formatting ---------------------------------------------------------------
    def to_harte(self, prefer_flats: bool | None = None) -> str:
        if self.root is None:
            return self.quality  # "N" or "X"
        root = pc_to_name(self.root, prefer_flats)
        if self.quality == "custom":
            degrees = ",".join(_semitones_to_degree(i, "maj") for i in self.intervals if i)
            label = f"{root}:({degrees})"
        else:
            base = set(QUALITY_INTERVALS[self.quality])
            added = [i for i in self.intervals if i not in base]
            removed = [i for i in QUALITY_INTERVALS[self.quality] if i not in self.intervals]
            label = root if self.quality == "maj" and not added and not removed \
                else f"{root}:{self.quality}"
            ext = [_semitones_to_degree(i, self.quality) for i in added]
            ext += ["*" + _semitones_to_degree(i, self.quality) for i in removed]
            if ext:
                label = f"{root}:{self.quality}({','.join(ext)})"
        if self.bass:
            label += "/" + _semitones_to_degree(self.bass, self.quality)
        return label

    def to_figure(self, prefer_flats: bool | None = None) -> str:
        """Lead-sheet symbol, e.g. 'Am', 'G7', 'C/E', 'Bbmaj7'. Empty string for N/X."""
        if self.root is None:
            return ""
        suffix = _FIGURE_SUFFIX.get(self.quality, "")
        fig = pc_to_name(self.root, prefer_flats) + suffix
        if self.bass:
            fig += "/" + pc_to_name(self.bass_pc, prefer_flats)
        return fig

    def transpose(self, semitones: int) -> Chord:
        if self.root is None:
            return self
        return Chord(root=(self.root + semitones) % 12, quality=self.quality,
                     bass=self.bass, intervals=self.intervals)


def chord_from_pitch_classes(root: int, pcs: set[int] | frozenset[int],
                             bass_pc: int | None = None) -> Chord:
    """Name a chord from its root and actual pitch classes (not a symbol's 'kind' text).

    Exact match against QUALITY_INTERVALS first; otherwise the largest known quality
    contained in the set, with the remaining tones as Harte extensions
    (e.g. {C, E, G, D} -> ``C:maj(2)``, {C, G} -> ``C:(5)``).
    """
    root %= 12
    rel = {(pc - root) % 12 for pc in pcs} | {0}
    bass = ((bass_pc - root) % 12) if bass_pc is not None else 0
    for quality, ivs in QUALITY_INTERVALS.items():
        if set(ivs) == rel:
            return Chord(root=root, quality=quality, bass=bass, intervals=ivs)
    # Prefer the biggest contained quality; ties broken by dict order (maj before sus2...).
    contained = [(len(ivs), -i, q) for i, (q, ivs) in enumerate(QUALITY_INTERVALS.items())
                 if set(ivs) <= rel and len(ivs) >= 3]
    if contained:
        _, _, quality = max(contained)
        base = QUALITY_INTERVALS[quality]
        extras = sorted(rel - set(base))
        return Chord(root=root, quality=quality, bass=bass, intervals=tuple(base) + tuple(extras))
    return Chord(root=root, quality="custom", bass=bass, intervals=tuple(sorted(rel)))


def normalize_label(label: str) -> str:
    """Canonical Harte spelling (neutral enharmonics), e.g. 'C:maj' -> 'C', 'A#:min' -> 'Bb:min'."""
    return Chord.parse(label).to_harte()
