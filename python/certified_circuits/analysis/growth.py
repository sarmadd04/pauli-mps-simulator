from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from certified_circuits.circuits import FloatArray


@dataclass(frozen=True)
class Growth:
    exponential_rate: float
    polynomial_degree: float
    exponential_aic: float
    polynomial_aic: float

    @property
    def preferred(self) -> str:
        return "exponential" if self.exponential_aic < self.polynomial_aic else "polynomial"


def _line(x: FloatArray, y: FloatArray) -> tuple[float, float]:
    slope, intercept = np.polyfit(x, y, 1)
    residual = float(np.mean((y - slope * x - intercept) ** 2))
    return float(slope), len(x) * np.log(max(residual, 1e-12)) + 2 * 3


def fit_growth(qubits: FloatArray, costs: FloatArray) -> Growth:
    sizes, logs = np.asarray(qubits, dtype=np.float64), np.log(costs)
    rate, exponential = _line(sizes, logs)
    degree, polynomial = _line(np.log(sizes), logs)
    return Growth(rate, degree, exponential, polynomial)


def bootstrap_growth(
    groups: dict[int, FloatArray], replicates: int = 1000, seed: int = 0
) -> dict[str, object]:
    sizes = np.array(sorted(groups), dtype=np.float64)

    def fit(samples: list[FloatArray]) -> Growth:
        return fit_growth(sizes, np.array([np.median(sample) for sample in samples]))

    observed = [groups[int(size)] for size in sizes]
    rng = np.random.default_rng(seed)
    draws = [
        fit([sample[rng.integers(0, len(sample), len(sample))] for sample in observed])
        for _ in range(replicates)
    ]
    best = fit(observed)

    def interval(name: str) -> dict[str, float]:
        values = [getattr(draw, name) for draw in draws]
        low, high = np.percentile(values, [2.5, 97.5])
        return {
            "estimate": round(getattr(best, name), 3),
            "low": round(float(low), 3),
            "high": round(float(high), 3),
        }

    return {
        "sizes": [int(size) for size in sizes],
        "exponential_rate": interval("exponential_rate"),
        "polynomial_degree": interval("polynomial_degree"),
        "aic_difference": round(best.exponential_aic - best.polynomial_aic, 2),
        "preferred": best.preferred,
    }
