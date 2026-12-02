"""Load annotation items and resolve their audio (ADR-025).

Audio is found by filename + sha256 in the given directories (a hash cache keeps repeated
runs fast), or regenerated from the item's ``audio_recipe``. In ``portable`` mode only
recipes are used, so a local run and a CI run evaluate exactly the same thing.
"""

from __future__ import annotations

import glob
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from chordscribe.annotations.annotate import load_item
from chordscribe.annotations.models import AnnotationItem, AudioRecipe
from chordscribe.pipeline.audio_io import save_wav, sha256_file
from chordscribe.pipeline.models import Note

log = logging.getLogger("chordscribe.evals")


@dataclass
class EvalItem:
    item: AnnotationItem
    directory: Path
    melody: list[Note] | None            # None if the local-only melody file is absent
    audio_path: Path | None
    regenerated: bool
    skip_reason: str | None = None


class AudioIndex:
    """sha256 of files, cached by (path, size, mtime) — hashing a 1 GB video every run is slow."""

    def __init__(self, cache_file: Path) -> None:
        self.cache_file = cache_file
        self._cache: dict[str, list[object]] = {}
        if cache_file.exists():
            try:
                self._cache = json.loads(cache_file.read_text(encoding="utf-8"))
            except ValueError:
                self._cache = {}

    def sha256(self, path: Path) -> str:
        st = path.stat()
        key = str(path.resolve())
        hit = self._cache.get(key)
        if hit and hit[0] == st.st_size and hit[1] == st.st_mtime:
            return str(hit[2])
        digest = sha256_file(path)
        self._cache[key] = [st.st_size, st.st_mtime, digest]
        return digest

    def find(self, filename: str, sha: str, dirs: list[Path]) -> Path | None:
        for d in dirs:
            if not d.exists():
                continue
            # escape: real filenames contain glob metacharacters, e.g. "[ 官方MV ]"
            for candidate in d.rglob(glob.escape(filename)):
                if candidate.is_file() and self.sha256(candidate) == sha:
                    return candidate
        return None

    def save(self) -> None:
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_text(json.dumps(self._cache), encoding="utf-8", newline="\n")


def regenerate(recipe: AudioRecipe, item_id: str, cache_dir: Path) -> tuple[Path | None, str]:
    """Render audio from a recipe into the cache. Returns (path, reason-if-None)."""
    out = cache_dir / "regenerated" / f"{item_id}.wav"
    if out.exists():
        return out, ""
    out.parent.mkdir(parents=True, exist_ok=True)
    if recipe.kind == "synth_suite":
        from chordscribe.evals.synthetic_suite import SUITE, render_suite_song

        if recipe.name not in SUITE:
            return None, f"unknown suite song {recipe.name!r}"
        save_wav(out, render_suite_song(recipe.name, recipe.sample_rate), recipe.sample_rate)
        return out, ""

    score = Path(recipe.score) if recipe.score else None
    if score is None or not score.exists():
        return None, f"recipe score not found: {recipe.score}"
    from chordscribe.annotations import alignment
    from chordscribe.annotations.score_io import extract_score

    data = extract_score(score, recipe.melody_part, recipe.harmony_part)
    if recipe.renderer == "additive":
        y = alignment.render_score(data, alignment.score_tempo_map(data), recipe.sample_rate)
        save_wav(out, y, recipe.sample_rate)
        return out, ""
    import subprocess

    from chordscribe.pipeline.score import find_musescore

    exe = find_musescore()
    if exe is None:
        return None, "recipe needs MuseScore, which is not installed"
    subprocess.run([exe, "-o", str(out), str(score)], capture_output=True, timeout=600)
    return (out, "") if out.exists() else (None, "MuseScore render failed")


def load_dataset(root: Path, audio_dirs: list[Path], cache_dir: Path,
                 portable: bool = False) -> list[EvalItem]:
    """All items under ``root`` (one directory each, with annotation.json), audio resolved."""
    index = AudioIndex(cache_dir / "audio_index.json")
    items: list[EvalItem] = []
    for d in sorted(p for p in root.iterdir() if (p / "annotation.json").exists()):
        item, melody = load_item(d)
        path: Path | None = None
        regenerated = False
        reason = ""
        if not portable and item.audio is not None:
            path = index.find(item.audio.filename, item.audio.sha256, audio_dirs)
            if path is None:
                searched = [str(a) for a in audio_dirs]
                reason = f"audio {item.audio.filename!r} not found in {searched}"
        if path is None and item.audio_recipe is not None:
            path, why = regenerate(item.audio_recipe, item.id, cache_dir)
            regenerated = path is not None
            reason = why or reason
        elif path is None and portable:
            reason = "not portable (no audio recipe)"
        if item.audio is None and item.audio_recipe is None:
            reason = "item has no audio"
        items.append(EvalItem(item=item, directory=d, melody=melody, audio_path=path,
                              regenerated=regenerated,
                              skip_reason=None if path is not None else reason))
    index.save()
    return items


def dataset_hash(items: list[EvalItem]) -> str:
    """Identity of the labels being evaluated (annotation contents, not audio)."""
    import hashlib

    h = hashlib.sha256()
    for ei in items:
        # labels and metadata, not the timestamp: re-generating an identical item keeps the hash
        h.update(ei.item.model_dump_json(exclude={"created_at"}).encode("utf-8"))
    return h.hexdigest()[:16]
