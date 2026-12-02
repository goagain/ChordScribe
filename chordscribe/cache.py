"""Content-addressed stage cache (ADR-004).

key = sha256(stage name, stage version, config fingerprint, input fingerprint)

Entry layout: ``<root>/<stage>/<key[:2]>/<key>/output.json`` plus the stage's artifacts.
Entries are built in a temp directory and renamed into place, so a crash never leaves a
partial entry that would later read as a cache hit.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel

OUTPUT_FILE = "output.json"
META_FILE = "meta.json"      # who produced the entry: device, compute time, timestamp

log = logging.getLogger("chordscribe.cache")


def _strip_paths(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_paths(v) for k, v in obj.items()
                if k != "path" and not k.endswith("_path")}
    if isinstance(obj, list):
        return [_strip_paths(v) for v in obj]
    return obj


def fingerprint(model: BaseModel) -> Any:
    """JSON-able view of a model with every path field removed (content hashes remain)."""
    return _strip_paths(model.model_dump(mode="json"))


def cache_key(stage_name: str, stage_version: str, config: dict[str, Any], inp: BaseModel) -> str:
    payload = {
        "stage": stage_name,
        "version": stage_version,
        "config": config,
        "input": fingerprint(inp),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class StageCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def entry_dir(self, stage_name: str, key: str) -> Path:
        return self.root / stage_name / key[:2] / key

    def load(self, stage_name: str, key: str, model: type[BaseModel]) -> BaseModel | None:
        f = self.entry_dir(stage_name, key) / OUTPUT_FILE
        if not f.is_file():
            return None
        try:
            return model.model_validate_json(f.read_text(encoding="utf-8"))
        except ValueError as e:
            # Corrupt or schema-incompatible entry: treat as a miss; it will be overwritten.
            # Logged loudly — a silent miss here once hid a serialization bug.
            log.warning("Invalid cache entry %s/%s, recomputing: %s", stage_name, key[:12],
                        str(e).splitlines()[0])
            return None

    def load_meta(self, stage_name: str, key: str) -> dict[str, Any]:
        f = self.entry_dir(stage_name, key) / META_FILE
        try:
            return dict(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return {}

    def new_work_dir(self, stage_name: str, key: str) -> Path:
        final = self.entry_dir(stage_name, key)
        work = final.parent / f".{key}.tmp-{uuid.uuid4().hex[:8]}"
        work.mkdir(parents=True)
        return work

    def commit(self, stage_name: str, key: str, work_dir: Path, output: BaseModel,
               meta: dict[str, Any] | None = None) -> None:
        (work_dir / OUTPUT_FILE).write_text(output.model_dump_json(indent=2),
            encoding="utf-8", newline="\n")
        (work_dir / META_FILE).write_text(json.dumps(meta or {}, indent=2),
            encoding="utf-8", newline="\n")
        final = self.entry_dir(stage_name, key)
        if final.exists():  # forced recompute, or another worker finished first
            shutil.rmtree(final)
        work_dir.rename(final)

    def discard(self, work_dir: Path) -> None:
        shutil.rmtree(work_dir, ignore_errors=True)
