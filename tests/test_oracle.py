from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest
from certified_circuits.circuits import BoundCircuit, Cx, Cz, Hadamard, ObservableTerms, Rotation
from certified_circuits.oracle import batched_model, exact_state, exact_value
from certified_circuits.random_instances import random_circuit, random_observable
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

TOLERANCE = 1e-10
CIRCUITS = 200


def random_case(seed: int) -> tuple[BoundCircuit, ObservableTerms]:
    rng = np.random.default_rng(seed)
    qubits = int(rng.integers(2, 8))
    circuit = random_circuit(rng, qubits, int(rng.integers(1, 6)), 2 * qubits)
    return circuit, random_observable(rng, qubits)


def to_qiskit(bound: BoundCircuit) -> QuantumCircuit:
    circuit = QuantumCircuit(bound.qubits)
    angles = iter(bound.angles)
    for gate in bound.circuit.gates:
        if isinstance(gate, Cz):
            circuit.cz(gate.a, gate.b)
        elif isinstance(gate, Cx):
            circuit.cx(gate.control, gate.target)
        elif isinstance(gate, Hadamard):
            circuit.h(gate.qubit)
        elif len(gate.axis) == 1:
            qubit, symbol = gate.axis[0]
            getattr(circuit, f"r{symbol.lower()}")(next(angles), qubit)
        else:
            _rotate_pair(circuit, gate, next(angles))
    return circuit


def _rotate_pair(circuit: QuantumCircuit, gate: Rotation, angle: float) -> None:
    for qubit, symbol in gate.axis:
        if symbol == "X":
            circuit.h(qubit)
        elif symbol == "Y":
            circuit.rx(np.pi / 2, qubit)
    circuit.rzz(angle, *gate.qubits)
    for qubit, symbol in gate.axis:
        if symbol == "X":
            circuit.h(qubit)
        elif symbol == "Y":
            circuit.rx(-np.pi / 2, qubit)


def pennylane_value(bound: BoundCircuit, observable: ObservableTerms) -> float:
    single = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}

    @qml.qnode(qml.device("default.qubit", wires=bound.qubits))
    def run() -> object:
        angles = iter(bound.angles)
        for gate in bound.circuit.gates:
            if isinstance(gate, Cz):
                qml.CZ(wires=gate.qubits)
            elif isinstance(gate, Cx):
                qml.CNOT(wires=gate.qubits)
            elif isinstance(gate, Hadamard):
                qml.Hadamard(wires=gate.qubit)
            else:
                word = "".join(symbol for _, symbol in gate.axis)
                qml.PauliRot(next(angles), word, wires=gate.qubits)
        words = [
            qml.prod(*(single[s](q) for q, s in enumerate(word) if s != "I"))
            for word, _ in observable
        ]
        return qml.expval(qml.dot([weight for _, weight in observable], words))

    return float(run())


@pytest.mark.parametrize("first", range(0, CIRCUITS, 20))
def test_oracle_matches_qiskit_and_pennylane(first: int) -> None:
    for seed in range(first, first + 20):
        circuit, observable = random_case(seed)
        value = exact_value(circuit, observable)
        terms = [(word[::-1], weight) for word, weight in observable]
        reference = Statevector(to_qiskit(circuit)).expectation_value(
            SparsePauliOp.from_list(terms)
        )
        assert value == pytest.approx(reference.real, abs=TOLERANCE)
        assert value == pytest.approx(pennylane_value(circuit, observable), abs=TOLERANCE)


def test_jax_and_numpy_evaluations_agree() -> None:
    for seed in range(10):
        circuit, observable = random_case(seed)
        model = batched_model(circuit.circuit, observable)
        value = model(np.zeros(1), np.zeros((1, 1)))[0]
        assert float(value) == pytest.approx(exact_value(circuit, observable), abs=TOLERANCE)


def test_states_stay_normalized() -> None:
    circuit, _ = random_case(3)
    assert np.linalg.norm(exact_state(circuit)) == pytest.approx(1.0, abs=TOLERANCE)
