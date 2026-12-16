from __future__ import annotations

from typing import Literal

from certified_circuits.circuits import Circuit, Cz, Gate, average_z, encoded, rx, ry, rz, trainable
from certified_circuits.models.base import QuantumModel

Topology = Literal["ring", "varying"]


def entangling_pairs(topology: Topology, qubits: int, layer: int) -> list[tuple[int, int]]:
    reach = 1 if topology == "ring" else 1 + layer % max(1, qubits // 2 - 1)
    return [(q, (q + reach) % qubits) for q in range(qubits)]


def reupload(qubits: int, depth: int, topology: Topology) -> QuantumModel:
    weights = qubits * depth
    layers: list[tuple[Gate, ...]] = []
    for layer in range(depth):
        gates: list[Gate] = []
        for q in range(qubits):
            site = layer * qubits + q
            gates += [
                rx(q, encoded(q, weight=site)),
                ry(q, trainable(weights + 2 * site)),
                rz(q, trainable(weights + 2 * site + 1)),
            ]
        gates += [Cz(a=a, b=b) for a, b in entangling_pairs(topology, qubits, layer)]
        layers.append(tuple(gates))
    layers.append(tuple(ry(q, trainable(3 * weights + q)) for q in range(qubits)))
    return QuantumModel(
        name=f"reupload-{topology}",
        circuit=Circuit(qubits=qubits, layers=tuple(layers)),
        observable=average_z(qubits, [0]),
        weight_count=weights,
    )
