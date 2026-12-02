"""Shared fixtures. All audio is synthesized on the fly — nothing binary is committed."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from pydantic import BaseModel

from chordscribe.pipeline.audio_io import audio_ref
from chordscribe.pipeline.base import Stage, StageContext, Storage
from chordscribe.pipeline.models import AudioRef
from chordscribe.synth import DEMO_SONG, GroundTruth, SynthSong, render


@pytest.fixture(scope="session")
def demo_render() -> tuple[np.ndarray, GroundTruth]:
    return render(DEMO_SONG, sr=22050)


@pytest.fixture(scope="session")
def melody_only_render() -> tuple[np.ndarray, GroundTruth]:
    """The demo melody alone (no chords/drums): clean monophonic input."""
    song = SynthSong(chords=[("N", d) for _, d in DEMO_SONG.chords], melody=DEMO_SONG.melody,
                     bpm=DEMO_SONG.bpm, drums=False)
    return render(song, sr=22050)


@pytest.fixture
def storage(tmp_path: Path) -> Storage:
    return Storage(tmp_path / "cache")


def write_wav(path: Path, y: np.ndarray, sr: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sr, subtype="FLOAT")
    return path


def wav_ref(storage: Storage, name: str, y: np.ndarray, sr: int) -> AudioRef:
    """Write audio into storage and return an AudioRef to it."""
    path = write_wav(storage.root / "fixtures" / name, y, sr)
    return audio_ref(path, storage.to_stored(path))


def run_stage(stage: Stage[Any, Any], inp: BaseModel, storage: Storage,
              device: str = "cpu") -> Any:
    """Run one stage in isolation (no cache) — the 'independently testable' contract."""
    work = storage.root / "work" / stage.name
    work.mkdir(parents=True, exist_ok=True)
    ctx = StageContext(storage=storage, work_dir=work, final_dir=work, device=device,
                       log=logging.getLogger(f"test.{stage.name}"))
    return stage.run(inp, ctx)
