"""Audio file helpers (soundfile-based; no torchaudio)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from chordscribe.pipeline.models import AudioRef


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_audio(path: Path, sr: int | None = None, mono: bool = True) -> tuple[np.ndarray, int]:
    """Returns (samples, sr). Mono -> shape (n,); stereo -> shape (channels, n)."""
    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)  # (n, ch)
    y = data.T  # (ch, n)
    if mono:
        y = y.mean(axis=0)
    if sr is not None and sr != file_sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
        file_sr = sr
    return np.ascontiguousarray(y), file_sr


def save_wav(path: Path, y: np.ndarray, sr: int) -> None:
    """Write float32 WAV. Accepts (n,) or (channels, n)."""
    data = y.T if y.ndim == 2 else y
    sf.write(str(path), data, sr, subtype="FLOAT")


def audio_ref(path: Path, stored_path: str) -> AudioRef:
    info = sf.info(str(path))
    return AudioRef(
        path=stored_path,
        sha256=sha256_file(path),
        sample_rate=info.samplerate,
        channels=info.channels,
        duration_s=info.frames / info.samplerate,
    )


def load_mix(paths: list[Path], sr: int) -> np.ndarray:
    """Load several files as mono at ``sr`` and sum them (e.g. bass + other stems)."""
    signals = [load_audio(p, sr=sr)[0] for p in paths]
    n = max(len(s) for s in signals)
    mix = np.zeros(n, dtype=np.float32)
    for s in signals:
        mix[: len(s)] += s
    return mix
