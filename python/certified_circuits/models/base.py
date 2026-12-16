from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from certified_circuits.circuits import Circuit, FloatArray, ObservableTerms

FeatureMap = Callable[[FloatArray], FloatArray]


def unchanged(features: FloatArray) -> FloatArray:
    return features


@dataclass(frozen=True)
class QuantumModel:
    name: str
    circuit: Circuit
    observable: ObservableTerms
    weight_count: int = 0
    prepare: FeatureMap = unchanged

    @property
    def qubits(self) -> int:
        return self.circuit.qubits

    @property
    def parameter_count(self) -> int:
        return self.circuit.parameter_count

    def initial_parameters(self, rng: np.random.Generator) -> FloatArray:
        angles = rng.normal(0.0, 0.3, self.parameter_count)
        angles[: self.weight_count] = 0.5
        return angles

    def random_parameters(self, rng: np.random.Generator) -> FloatArray:
        angles = rng.uniform(-np.pi, np.pi, self.parameter_count)
        angles[: self.weight_count] = 1.0
        return angles
