"""Stage base class, storage resolver and per-run context."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel

from chordscribe.pipeline.models import Resource

InT = TypeVar("InT", bound=BaseModel)
OutT = TypeVar("OutT", bound=BaseModel)


class Storage:
    """Maps between stored (relative, POSIX) paths and real paths under one root.

    The root is the cache directory. Paths outside the root (e.g. the user's input file)
    are kept absolute. This is the single place to swap for an object store (ADR-014).
    """

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, stored: str) -> Path:
        p = Path(stored)
        return p if p.is_absolute() else self.root / p

    def to_stored(self, path: Path) -> str:
        path = path.resolve()
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return str(path)


@dataclass
class StageContext:
    storage: Storage
    work_dir: Path          # where the stage writes artifacts now (temp dir inside the cache)
    final_dir: Path         # where they will live once the cache entry is committed
    device: str             # "cpu" | "cuda" | "mps"
    log: logging.Logger

    def artifact_path(self, name: str) -> Path:
        """Path to write an artifact to during ``run``."""
        return self.work_dir / name

    def artifact_ref(self, name: str) -> str:
        """Stored (relative) path the artifact will have after commit — put this in outputs."""
        return self.storage.to_stored(self.final_dir / name)

    def resolve(self, stored: str) -> Path:
        return self.storage.resolve(stored)


class Stage(ABC, Generic[InT, OutT]):
    """One pipeline step: typed input -> typed output, plus artifacts.

    Subclasses set ``name``, ``version`` (bump when output semantics change — it is part
    of the cache key) and ``output_model``; they implement ``config_fingerprint`` (every
    parameter that affects the output) and ``run``.
    """

    name: ClassVar[str]
    version: ClassVar[str]
    output_model: ClassVar[type[BaseModel]]

    @property
    def resource(self) -> Resource:
        """Preferred hardware. Routing (ADR-013/015) and device selection use this."""
        return "cpu"

    @abstractmethod
    def config_fingerprint(self) -> dict[str, Any]: ...

    @abstractmethod
    def run(self, inp: InT, ctx: StageContext) -> OutT: ...


class StageError(RuntimeError):
    """A stage failed for a reason the user can act on (missing extra, bad input...)."""
