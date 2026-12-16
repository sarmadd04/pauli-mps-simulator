from __future__ import annotations

from certified_circuits.circuits import (
    Circuit,
    Cx,
    Gate,
    Rotation,
    average_z,
    ry,
    rz,
    rzz,
    trainable,
)
from certified_circuits.models.base import QuantumModel

PARAMETERS_PER_STAGE = 10


def _convolve(a: int, b: int, first: int) -> list[Gate]:
    return [
        ry(a, trainable(first)),
        rz(a, trainable(first + 1)),
        ry(b, trainable(first + 2)),
        rz(b, trainable(first + 3)),
        rzz(a, b, trainable(first + 4)),
        Rotation(axis=((a, "X"), (b, "X")), angle=trainable(first + 5)),
        ry(a, trainable(first + 6)),
        ry(b, trainable(first + 7)),
    ]


def qcnn(qubits: int, stages: int = 3) -> QuantumModel:
    if qubits % 2**stages:
        raise ValueError(f"{stages} pooling stages need a multiple of {2**stages} qubits")
    active = list(range(qubits))
    layers: list[tuple[Gate, ...]] = []
    for stage in range(stages):
        first = stage * PARAMETERS_PER_STAGE
        for offset in (0, 1):
            pairs = zip(active[offset::2], active[offset + 1 :: 2], strict=False)
            layers.append(tuple(g for a, b in pairs for g in _convolve(a, b, first)))
        pooling: list[Gate] = []
        for kept, measured in zip(active[::2], active[1::2], strict=True):
            pooling += [
                ry(measured, trainable(first + 8)),
                Cx(control=measured, target=kept),
                ry(kept, trainable(first + 9)),
            ]
        layers.append(tuple(pooling))
        active = active[::2]
    return QuantumModel(
        name="qcnn",
        circuit=Circuit(qubits=qubits, layers=tuple(layer for layer in layers if layer)),
        observable=average_z(qubits, active),
    )
