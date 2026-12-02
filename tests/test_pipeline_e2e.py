"""End-to-end: the CLI on a synthetic song, plus cache behaviour across reruns/renames."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from chordscribe.cli import app
from chordscribe.synth import GroundTruth
from tests.conftest import write_wav


@pytest.mark.slow
def test_cli_run_end_to_end_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      demo_render: tuple[np.ndarray, GroundTruth]) -> None:
    y, truth = demo_render
    monkeypatch.setenv("CHORDSCRIBE_CACHE_DIR", str(tmp_path / "cache"))
    src = write_wav(tmp_path / "song.wav", y, 22050)
    out = tmp_path / "out"
    runner = CliRunner()

    res = runner.invoke(app, ["run", str(src), "--out", str(out), "--no-separate", "--no-pdf",
                              "--instrument", "alto_sax"])
    assert res.exit_code == 0, res.output
    for name in ("chords.lab", "melody.mid", "score.musicxml", "score_alto_sax.musicxml",
                 "analysis.json"):
        assert (out / name).is_file(), name

    analysis = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert analysis["key"]["tonic"] == "C" and analysis["key"]["mode"] == "major"
    labels = [line.split("\t")[2] for line in
              (out / "chords.lab").read_text(encoding="utf-8").splitlines()]
    assert labels == [lab for _, _, lab in truth.chords]
    assert all(s["cache_hit"] is False for s in analysis["report"]["stages"])

    # Same content under a different name and directory -> every stage is a cache hit.
    moved = tmp_path / "elsewhere" / "renamed.wav"
    moved.parent.mkdir()
    shutil.copyfile(src, moved)
    res2 = runner.invoke(app, ["run", str(moved), "--out", str(tmp_path / "out2"),
                               "--no-separate", "--no-pdf", "--instrument", "alto_sax"])
    assert res2.exit_code == 0, res2.output
    a2 = json.loads((tmp_path / "out2" / "analysis.json").read_text(encoding="utf-8"))
    # score's input includes the title (file stem), so it legitimately reruns
    hits = {s["name"]: s["cache_hit"] for s in a2["report"]["stages"]}
    assert all(v for k, v in hits.items() if k != "score"), hits

    # Changing one stage's config invalidates that stage and its dependents only.
    res3 = runner.invoke(app, ["run", str(src), "--out", str(tmp_path / "out3"),
                               "--no-separate", "--no-pdf", "--vocab", "sevenths"])
    assert res3.exit_code == 0, res3.output
    a3 = json.loads((tmp_path / "out3" / "analysis.json").read_text(encoding="utf-8"))
    hits3 = {s["name"]: s["cache_hit"] for s in a3["report"]["stages"]}
    assert hits3["extract"] and hits3["rhythm"] and hits3["key"] and hits3["melody"]
    assert not hits3["chords"]


def test_missing_demucs_gives_actionable_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               demo_render: tuple[np.ndarray, GroundTruth]
                                               ) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args, **kwargs):  # type: ignore[no-untyped-def]
        if name.startswith("demucs"):
            raise ImportError("simulated")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setenv("CHORDSCRIBE_CACHE_DIR", str(tmp_path / "cache"))
    y, _ = demo_render
    src = write_wav(tmp_path / "song.wav", y[: 22050 * 3], 22050)
    res = CliRunner().invoke(app, ["run", str(src), "--out", str(tmp_path / "o")])
    assert res.exit_code == 1
    assert "uv sync --extra separation" in res.output
