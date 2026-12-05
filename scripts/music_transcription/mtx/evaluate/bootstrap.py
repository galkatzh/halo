"""The paired bootstrap every comparison of two systems uses: the mean of their per-item differences, with a 95%
percentile interval from resampling the items."""

from __future__ import annotations

import random
from collections.abc import Sequence

RESAMPLES = 10_000
SEED = 0


def bootstrap_mean_difference(
    diffs: Sequence[float], *, resamples: int = RESAMPLES, seed: int = SEED
) -> tuple[float, float, float]:
    """`(mean, low, high)` of the paired differences `diffs`: their mean and its 95% percentile-bootstrap interval.
    Raises ValueError on no differences."""
    if not diffs:
        raise ValueError("no paired differences to resample")
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    return sum(diffs) / n, means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]
