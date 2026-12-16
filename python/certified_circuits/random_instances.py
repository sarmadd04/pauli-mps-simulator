from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from certified_circuits.certify import (
    METHODS,
    MethodName,
    NormBound,
    Result,
    Settings,
    certify_fixed,
    cliques,
)
from certified_circuits.circuits import (
    BoundCircuit,
    Circuit,
    Cx,
    Cz,
    Gate,
    Hadamard,
    ObservableTerms,
    Rotation,
    fixed,
)
from certified_circuits.oracle import exact_value

Symbol = Literal["X", "Y", "Z"]
SYMBOLS: tuple[Symbol, ...] = ("X", "Y", "Z")


@dataclass(frozen=True)
class Instance:
    circuit: BoundCircuit
    observable: ObservableTerms
    settings: Settings
    method: MethodName

    def solve(self) -> Result:
        return certify_fixed(
            [self.circuit], self.observable, self.settings, self.method, workers=1
        )[0]

    def exact(self) -> float:
        return exact_value(self.circuit, self.observable)


def _random_gate(rng: np.random.Generator, qubits: int) -> Gate:
    a, b = (int(q) for q in rng.choice(qubits, 2, replace=False))
    kind = rng.integers(0, 10)
    angle = fixed(float(rng.normal(0.0, rng.choice([0.2, 1.0, 3.0]))))
    if kind < 5:
        return Rotation(axis=((a, SYMBOLS[rng.integers(3)]),), angle=angle)
    if kind < 7:
        return Rotation(
            axis=((a, SYMBOLS[rng.integers(3)]), (b, SYMBOLS[rng.integers(3)])), angle=angle
        )
    if kind == 7:
        return Cz(a=a, b=b)
    if kind == 8:
        return Cx(control=a, target=b)
    return Hadamard(qubit=a)


def random_circuit(
    rng: np.random.Generator, qubits: int, depth: int, gates_per_layer: int
) -> BoundCircuit:
    layers = tuple(
        tuple(_random_gate(rng, qubits) for _ in range(gates_per_layer)) for _ in range(depth)
    )
    return Circuit(qubits=qubits, layers=layers).bind()


def random_observable(rng: np.random.Generator, qubits: int) -> ObservableTerms:
    words: dict[str, float] = {}
    for _ in range(rng.integers(1, 4)):
        symbols = ["I"] * qubits
        for qubit in rng.choice(qubits, rng.integers(1, 3), replace=False):
            symbols[qubit] = str(rng.choice(SYMBOLS))
        words["".join(symbols)] = float(rng.normal())
    return list(words.items())


def random_instance(seed: int, minimum_qubits: int = 4, maximum_qubits: int = 10) -> Instance:
    rng = np.random.default_rng(seed)
    qubits = int(rng.integers(minimum_qubits, maximum_qubits + 1))
    bound: NormBound = "absolute_sum" if rng.random() < 0.2 else cliques(int(rng.integers(1, 65)))
    settings = Settings(
        max_bond=int(rng.choice([1, 2, 3, 4, 6, 8, 16])),
        cutoff=float(10 ** rng.uniform(-4, -0.7)),
        max_terms=int(rng.choice([10, 100, 1000, 100_000])),
        norm_bound=bound,
    )
    depth = int(rng.integers(1, 7))
    return Instance(
        circuit=random_circuit(rng, qubits, depth, int(rng.integers(qubits, 3 * qubits))),
        observable=random_observable(rng, qubits),
        settings=settings,
        method=METHODS[rng.integers(len(METHODS))],
    )
