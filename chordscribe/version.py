"""Package version (installed metadata, "dev" in a raw checkout)."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version


def version() -> str:
    try:
        return _pkg_version("chordscribe")
    except PackageNotFoundError:
        return "dev"
