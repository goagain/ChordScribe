"""Bootstrap statistics for small eval sets (ADR-027).

Items are the unit of resampling: per-item metric values are averaged (macro mean), and
the 95% interval comes from resampling items with replacement. Comparisons are *paired*
(same items, current minus baseline), which removes item difficulty from the variance.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from chordscribe.pipeline.models import Contract

N_BOOT = 2000
SEED = 0


class Stat(Contract):
    mean: float
    lo: float               # 95% bootstrap interval
    hi: float
    n: int                  # number of items with a value


def bootstrap_mean(values: Sequence[float | None], n_boot: int = N_BOOT, seed: int = SEED,
                   alpha: float = 0.05) -> Stat | None:
    x = np.asarray([v for v in values if v is not None], dtype=float)
    if len(x) == 0:
        return None
    if len(x) == 1:
        return Stat(mean=float(x[0]), lo=float(x[0]), hi=float(x[0]), n=1)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return Stat(mean=round(float(x.mean()), 4), lo=round(float(lo), 4), hi=round(float(hi), 4),
                n=len(x))


def paired_delta(current: dict[str, float | None], baseline: dict[str, float | None],
                 n_boot: int = N_BOOT, seed: int = SEED, alpha: float = 0.05) -> Stat | None:
    """Mean of per-item (current - baseline) over items where both have a value."""
    common = sorted(k for k in current.keys() & baseline.keys()
                    if current[k] is not None and baseline[k] is not None)
    diffs = [float(current[k]) - float(baseline[k]) for k in common]  # type: ignore[arg-type]
    return bootstrap_mean(diffs, n_boot=n_boot, seed=seed, alpha=alpha)
