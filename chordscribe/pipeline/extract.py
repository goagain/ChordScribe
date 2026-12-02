"""Stage 1 — decode any audio/video file to 44.1 kHz stereo float WAV with ffmpeg (ADR-005)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from chordscribe.config import ExtractConfig
from chordscribe.pipeline.audio_io import audio_ref
from chordscribe.pipeline.base import Stage, StageContext, StageError
from chordscribe.pipeline.models import AudioRef, ExtractInput

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


def find_ffmpeg() -> str:
    """System ffmpeg if on PATH, else the static binary bundled with imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_duration(path: Path, ffmpeg: str | None = None) -> float | None:
    """Container duration in seconds, parsed from ``ffmpeg -i`` (avoids needing ffprobe)."""
    proc = subprocess.run([ffmpeg or find_ffmpeg(), "-hide_banner", "-i", str(path)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = _DURATION_RE.search(proc.stderr)
    if not m:
        return None
    h, mnt, s = m.groups()
    return int(h) * 3600 + int(mnt) * 60 + float(s)


def decode_audio(src: Path, out: Path, sample_rate: int = 44100, start_s: float = 0.0,
                 duration_s: float | None = None, audio_stream: int | None = None,
                 channels: int = 2, sample_format: str = "pcm_f32le") -> None:
    """Decode any audio/video file to float WAV with ffmpeg. Raises StageError on failure."""
    cmd = [
        find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start_s:.3f}", "-i", str(src),
        *(["-t", f"{duration_s:.3f}"] if duration_s is not None else []),
        *(["-map", f"0:a:{audio_stream}"] if audio_stream is not None else []),
        "-vn", "-ac", str(channels), "-ar", str(sample_rate), "-c:a", sample_format, str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    if proc.returncode != 0 or not out.exists() or out.stat().st_size <= 44:
        raise StageError(f"ffmpeg could not extract audio from {src.name}: "
                         f"{proc.stderr.strip() or 'no audio stream?'}")


class ExtractStage(Stage[ExtractInput, AudioRef]):
    name = "extract"
    version = "1"
    output_model = AudioRef

    def __init__(self, config: ExtractConfig) -> None:
        self.config = config

    def config_fingerprint(self) -> dict[str, Any]:
        return self.config.model_dump()

    def run(self, inp: ExtractInput, ctx: StageContext) -> AudioRef:
        src = ctx.resolve(inp.source.path)
        ffmpeg = find_ffmpeg()
        cfg = self.config

        total = probe_duration(src, ffmpeg)
        if total is not None and total - cfg.start_s > cfg.max_duration_s:
            ctx.log.warning(
                "Input is %.1fs; keeping %.1fs-%.1fs (max_duration_s=%.0f, use --start to "
                "choose the window)", total, cfg.start_s, cfg.start_s + cfg.max_duration_s,
                cfg.max_duration_s)

        out = ctx.artifact_path("audio.wav")
        decode_audio(src, out, cfg.sample_rate, cfg.start_s, cfg.max_duration_s,
                     cfg.audio_stream)
        ref = audio_ref(out, ctx.artifact_ref("audio.wav"))
        if ref.duration_s < 1.0:
            raise StageError(f"Extracted audio is only {ref.duration_s:.2f}s long")
        return ref
