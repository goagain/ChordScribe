import subprocess
from pathlib import Path

import numpy as np
import pytest

from chordscribe.config import ExtractConfig, SeparateConfig
from chordscribe.pipeline.audio_io import sha256_file
from chordscribe.pipeline.base import StageError, Storage
from chordscribe.pipeline.extract import ExtractStage, find_ffmpeg
from chordscribe.pipeline.models import ExtractInput, FileRef, SeparateInput
from chordscribe.pipeline.separate import SeparateStage
from tests.conftest import run_stage, wav_ref, write_wav


def _src(path: Path) -> ExtractInput:
    return ExtractInput(source=FileRef(path=str(path), sha256=sha256_file(path)))


def test_extract_wav_to_stereo_44k(storage: Storage, tmp_path: Path) -> None:
    y = 0.3 * np.sin(2 * np.pi * 440 * np.arange(22050 * 3) / 22050)
    src = write_wav(tmp_path / "in.wav", y.astype(np.float32), 22050)
    ref = run_stage(ExtractStage(ExtractConfig()), _src(src), storage)
    assert ref.sample_rate == 44100 and ref.channels == 2
    assert ref.duration_s == pytest.approx(3.0, abs=0.05)
    assert not Path(ref.path).is_absolute()


def test_extract_trims_to_max_duration_and_start(storage: Storage, tmp_path: Path) -> None:
    y = np.zeros(22050 * 10, dtype=np.float32) + 0.01
    src = write_wav(tmp_path / "long.wav", y, 22050)
    ref = run_stage(ExtractStage(ExtractConfig(max_duration_s=4, start_s=2)), _src(src), storage)
    assert ref.duration_s == pytest.approx(4.0, abs=0.05)


def test_extract_from_mp4_video(storage: Storage, tmp_path: Path) -> None:
    """Make a tiny mp4 (test pattern + tone) with ffmpeg itself, then extract its audio."""
    mp4 = tmp_path / "clip.mp4"
    subprocess.run([find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10:duration=2",
                    "-f", "lavfi", "-i", "sine=frequency=330:duration=2",
                    "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(mp4)], check=True)
    ref = run_stage(ExtractStage(ExtractConfig()), _src(mp4), storage)
    assert ref.duration_s == pytest.approx(2.0, abs=0.1)


def test_extract_rejects_file_without_audio(storage: Storage, tmp_path: Path) -> None:
    bad = tmp_path / "notaudio.wav"
    bad.write_bytes(b"this is not audio")
    with pytest.raises(StageError):
        run_stage(ExtractStage(ExtractConfig()), _src(bad), storage)


def test_passthrough_separation(storage: Storage) -> None:
    ref = wav_ref(storage, "mix.wav", np.zeros(44100, dtype=np.float32), 44100)
    stems = run_stage(SeparateStage(SeparateConfig(backend="passthrough")),
                      SeparateInput(audio=ref), storage)
    assert not stems.separated
    assert stems.harmonic() == [ref] and stems.melody_source() == ref


def test_stage_resources() -> None:
    assert SeparateStage(SeparateConfig(backend="demucs")).resource == "gpu"
    assert SeparateStage(SeparateConfig(backend="passthrough")).resource == "cpu"


@pytest.mark.slow
def test_demucs_separation_produces_four_stems(storage: Storage, demo_render) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("demucs")
    from chordscribe.device import resolve_device

    y, _ = demo_render
    ref = wav_ref(storage, "mix.wav", np.stack([y, y], axis=1), 22050)
    stems = run_stage(SeparateStage(SeparateConfig()), SeparateInput(audio=ref), storage,
                      device=resolve_device())
    assert stems.separated
    for s in (stems.vocals, stems.bass, stems.drums, stems.other):
        assert s is not None and s.duration_s == pytest.approx(ref.duration_s, abs=0.1)


def test_extract_selects_audio_stream(storage: Storage, tmp_path: Path) -> None:
    """Two audio tracks (220 Hz / 880 Hz): --audio-stream picks the right one."""
    import librosa

    mkv = tmp_path / "two_tracks.mkv"
    subprocess.run([find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "sine=frequency=220:duration=2",
                    "-f", "lavfi", "-i", "sine=frequency=880:duration=2",
                    "-map", "0:a", "-map", "1:a", "-c:a", "flac", str(mkv)], check=True)
    for stream_idx, expected in ((0, 220), (1, 880)):
        ref = run_stage(ExtractStage(ExtractConfig(audio_stream=stream_idx)), _src(mkv),
                        storage)
        y, sr = librosa.load(str(storage.resolve(ref.path)), sr=None, mono=True)
        spectrum = np.abs(np.fft.rfft(y))
        peak = np.fft.rfftfreq(len(y), 1 / sr)[int(spectrum.argmax())]
        assert abs(peak - expected) < 5
