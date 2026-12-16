from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from certified_circuits.circuits import FloatArray
from certified_circuits.models.base import QuantumModel
from certified_circuits.models.reupload import Topology, reupload


@dataclass(frozen=True)
class BoundModel:
    model: QuantumModel
    parameters: FloatArray
    features: FloatArray


def randomized(model: QuantumModel, features: FloatArray, seed: int) -> BoundModel:
    return BoundModel(model, model.random_parameters(np.random.default_rng(seed)), features)


def resampled(
    source_parameters: FloatArray,
    source_features: FloatArray,
    source_qubits: int,
    source_depth: int,
    topology: Topology,
    qubits: int,
    depth: int,
    count: int,
    seed: int,
) -> BoundModel:
    rng = np.random.default_rng(seed)
    model = reupload(qubits, depth, topology)
    trained_weights = source_parameters[: source_qubits * source_depth].reshape(source_depth, -1)
    angles_end = 3 * source_qubits * source_depth
    trained_angles = source_parameters[source_qubits * source_depth : angles_end].reshape(
        source_depth, source_qubits, 2
    )
    final_angles = source_parameters[angles_end:]
    weights, angles = [], []
    for layer in range(depth):
        origin = layer % source_depth
        weights.append(trained_weights[origin, rng.integers(0, source_qubits, qubits)])
        angles.append(trained_angles[origin, rng.integers(0, source_qubits, qubits)].reshape(-1))
    final = final_angles[rng.integers(0, source_qubits, qubits)]
    parameters = np.concatenate([*weights, *angles, final])
    rows = rng.integers(0, len(source_features), size=(count, qubits))
    columns = rng.integers(0, source_qubits, size=(count, qubits))
    return BoundModel(model, parameters, source_features[rows, columns])
