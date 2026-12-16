from __future__ import annotations

from collections.abc import Callable

import numpy as np

from certified_circuits.circuits import FloatArray

REPLICATES = 2000


def bootstrap(
    samples: FloatArray,
    statistic: Callable[[FloatArray], float] = lambda values: float(np.median(values)),
    replicates: int = REPLICATES,
    seed: int = 0,
) -> dict[str, float | int]:
    rng = np.random.default_rng(seed)
    values = np.asarray(samples, dtype=np.float64)
    draws = [
        statistic(values[rng.integers(0, len(values), len(values))]) for _ in range(replicates)
    ]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "estimate": round(statistic(values), 4),
        "low": round(float(low), 4),
        "high": round(float(high), 4),
        "units": len(values),
    }
