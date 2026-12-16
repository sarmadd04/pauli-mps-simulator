from __future__ import annotations

import numpy as np

from certified_circuits.circuits import (
    Circuit,
    Cz,
    FloatArray,
    Gate,
    Hadamard,
    average_z,
    encoded,
    ry,
    rz,
    rzz,
    trainable,
)
from certified_circuits.models.base import QuantumModel

REPETITIONS = 2


def with_products(features: FloatArray) -> FloatArray:
    shifted = np.pi - features
    return np.concatenate([features, shifted[..., :-1] * shifted[..., 1:]], axis=-1)


def zz_map(qubits: int, depth: int) -> QuantumModel:
    layers: list[tuple[Gate, ...]] = []
    for _ in range(REPETITIONS):
        encode: list[Gate] = [Hadamard(qubit=q) for q in range(qubits)]
        encode += [rz(q, encoded(q, scale=2.0)) for q in range(qubits)]
        encode += [rzz(q, q + 1, encoded(qubits + q, scale=2.0)) for q in range(qubits - 1)]
        layers.append(tuple(encode))
    for layer in range(depth):
        gates: list[Gate] = []
        for q in range(qubits):
            index = 2 * (layer * qubits + q)
            gates += [ry(q, trainable(index)), rz(q, trainable(index + 1))]
        gates += [Cz(a=q, b=q + 1) for q in range(qubits - 1)]
        layers.append(tuple(gates))
    layers.append(tuple(ry(q, trainable(2 * depth * qubits + q)) for q in range(qubits)))
    return QuantumModel(
        name="zz-map",
        circuit=Circuit(qubits=qubits, layers=tuple(layers)),
        observable=average_z(qubits, [0]),
        prepare=with_products,
    )
