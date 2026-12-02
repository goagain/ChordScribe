import pytest

from chordscribe.theory import (
    Chord,
    key_prefers_flats,
    key_tonic_name,
    midi_to_name,
    name_to_pc,
    normalize_label,
    pc_to_name,
)


@pytest.mark.parametrize("name,pc", [("C", 0), ("C#", 1), ("Db", 1), ("B#", 0), ("Cb", 11),
                                     ("E-", 3), ("bb", 10)])
def test_name_to_pc(name: str, pc: int) -> None:
    assert name_to_pc(name) == pc


def test_pc_to_name_spellings() -> None:
    assert pc_to_name(10) == "Bb"
    assert pc_to_name(10, prefer_flats=False) == "A#"
    assert pc_to_name(6, prefer_flats=True) == "Gb"
    assert midi_to_name(60) == "C4"
    assert midi_to_name(70, prefer_flats=True) == "Bb4"


def test_key_spelling() -> None:
    assert key_prefers_flats(5, "major")            # F major
    assert key_prefers_flats(2, "minor")            # D minor (rel. F)
    assert not key_prefers_flats(7, "major")        # G major
    assert key_tonic_name(1, "major") == "Db"
    assert key_tonic_name(1, "minor") == "C#"


@pytest.mark.parametrize("label,root,pcs", [
    ("C", 0, {0, 4, 7}),
    ("C:maj", 0, {0, 4, 7}),
    ("A:min", 9, {9, 0, 4}),
    ("G:7", 7, {7, 11, 2, 5}),
    ("B:hdim7", 11, {11, 2, 5, 9}),
    ("C:maj(9)", 0, {0, 4, 7, 2}),
    ("C:7(*5)", 0, {0, 4, 10}),
    ("C:(3,5)", 0, {0, 4, 7}),
])
def test_parse_pitch_classes(label: str, root: int, pcs: set[int]) -> None:
    c = Chord.parse(label)
    assert c.root == root
    assert c.pitch_classes == pcs


def test_inversion_parse_and_format() -> None:
    c = Chord.parse("C:maj/3")
    assert c.bass_pc == 4
    assert c.to_harte() == "C/3"
    assert c.to_figure() == "C/E"
    assert Chord.parse("F#:min7/b7").to_figure(prefer_flats=False) == "F#m7/E"


@pytest.mark.parametrize("label", ["N", "X", "C", "A:min", "Bb:7/3", "C:maj(9)", "C:7(*5)",
                                   "Eb:dim7", "C:(3,5)"])
def test_harte_roundtrip(label: str) -> None:
    assert normalize_label(normalize_label(label)) == normalize_label(label)
    assert Chord.parse(normalize_label(label)).pitch_classes == Chord.parse(label).pitch_classes


def test_normalize_enharmonics_and_shorthand() -> None:
    assert normalize_label("C:maj") == "C"
    assert normalize_label("A#:min") == "Bb:min"


def test_transpose() -> None:
    assert Chord.parse("G:7/3").transpose(5).to_harte() == "C:7/3"
    assert Chord.parse("N").transpose(3).is_no_chord


def test_invalid_labels() -> None:
    with pytest.raises(ValueError):
        Chord.parse("H:maj")
    with pytest.raises(ValueError):
        Chord.parse("C:weird")
