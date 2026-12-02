"""Stage 2 — source separation: Demucs htdemucs (GPU-preferring) or passthrough (ADR-006)."""

from __future__ import annotations

from typing import Any

import numpy as np

from chordscribe.config import SeparateConfig
from chordscribe.pipeline.audio_io import audio_ref, load_audio, save_wav
from chordscribe.pipeline.base import Stage, StageContext, StageError
from chordscribe.pipeline.models import AudioRef, Resource, SeparateInput, Stems

INSTALL_HINT = ("Demucs is not installed. Install the extra with `uv sync --extra separation`, "
                "or run without separation: `--separator passthrough` / `--no-separate`.")


class SeparateStage(Stage[SeparateInput, Stems]):
    name = "separate"
    version = "1"
    output_model = Stems

    def __init__(self, config: SeparateConfig) -> None:
        self.config = config

    @property
    def resource(self) -> Resource:
        return "gpu" if self.config.backend == "demucs" else "cpu"

    def config_fingerprint(self) -> dict[str, Any]:
        if self.config.backend == "passthrough":
            return {"backend": "passthrough"}
        return self.config.model_dump()

    def run(self, inp: SeparateInput, ctx: StageContext) -> Stems:
        if self.config.backend == "passthrough":
            return Stems(mixture=inp.audio, separated=False, backend="passthrough")
        return self._run_demucs(inp.audio, ctx)

    def _run_demucs(self, audio: AudioRef, ctx: StageContext) -> Stems:
        try:
            import torch
            from demucs.apply import apply_model
            from demucs.pretrained import get_model
        except ImportError as e:
            raise StageError(INSTALL_HINT) from e

        model = get_model(self.config.model)
        model.eval()
        wav, _ = load_audio(ctx.resolve(audio.path), sr=model.samplerate, mono=False)
        if wav.shape[0] == 1:
            wav = np.repeat(wav, 2, axis=0)
        x = torch.from_numpy(wav)
        # Demucs expects input normalised by the mixture's statistics (as in demucs.separate).
        ref = x.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        x = (x - mean) / std
        ctx.log.info("Demucs %s on %s (%.1fs audio)", self.config.model, ctx.device,
                     audio.duration_s)
        with torch.no_grad():
            sources = apply_model(model, x[None], device=ctx.device, shifts=self.config.shifts,
                                  split=True, overlap=0.25, progress=False)[0]
        stem_audio = (sources * std + mean).cpu().numpy()

        refs: dict[str, AudioRef] = {}
        for stem_name, stem in zip(model.sources, stem_audio, strict=True):
            fname = f"{stem_name}.wav"
            save_wav(ctx.artifact_path(fname), stem, model.samplerate)
            refs[stem_name] = audio_ref(ctx.artifact_path(fname), ctx.artifact_ref(fname))
        return Stems(mixture=audio, vocals=refs.get("vocals"), bass=refs.get("bass"),
                     drums=refs.get("drums"), other=refs.get("other"), separated=True,
                     backend=f"demucs:{self.config.model}")
