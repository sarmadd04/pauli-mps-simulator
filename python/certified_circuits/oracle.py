from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from certified_circuits.circuits import (
    BoundCircuit,
    Circuit,
    ComplexArray,
    Cx,
    Cz,
    FloatArray,
    Hadamard,
    ObservableTerms,
    Rotation,
)

jax.config.update("jax_enable_x64", True)

ORACLE_LIMIT = 24
PAULI = {
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}
HADAMARD = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)


def _bit(qubits: int, qubit: int) -> np.ndarray:
    return (np.arange(1 << qubits) >> qubit) & 1


@dataclass
class SiteStep:
    qubit: int
    factors: list[tuple[np.ndarray | None, int]] = field(default_factory=list)

    def matrix(self, angles: Any, dtype: Any, xp: Any) -> Any:
        total = xp.eye(2, dtype=dtype)
        for pauli, index in self.factors:
            if pauli is None:
                factor = xp.asarray(HADAMARD, dtype=dtype)
            else:
                half = angles[index] / 2
                factor = xp.cos(half) * xp.eye(2, dtype=dtype) - 1j * xp.sin(half) * xp.asarray(
                    pauli, dtype=dtype
                )
            total = factor.astype(dtype) @ total
        return total

    def apply(self, state: Any, angles: Any, xp: Any) -> Any:
        matrix = self.matrix(angles, state.dtype, xp)
        blocks = state.reshape(-1, 2, 1 << self.qubit)
        zero, one = blocks[:, 0], blocks[:, 1]
        return xp.stack(
            [matrix[0, 0] * zero + matrix[0, 1] * one, matrix[1, 0] * zero + matrix[1, 1] * one],
            axis=1,
        ).reshape(-1)


@dataclass
class DiagonalStep:
    qubits: int
    signs: np.ndarray
    rotations: list[tuple[np.ndarray, int]] = field(default_factory=list)

    def apply(self, state: Any, angles: Any, xp: Any) -> Any:
        result = state * xp.asarray(self.signs, dtype=state.real.dtype)
        if self.rotations:
            phase = sum(
                angles[index] * xp.asarray(sign, dtype=state.real.dtype)
                for sign, index in self.rotations
            )
            result = result * xp.exp(-0.5j * phase).astype(state.dtype)
        return result


@dataclass
class WordStep:
    flip: int
    phases: np.ndarray
    index: int

    def apply(self, state: Any, angles: Any, xp: Any) -> Any:
        order = np.arange(len(self.phases)) ^ self.flip
        image = (state * xp.asarray(self.phases, dtype=state.dtype))[order]
        half = angles[self.index] / 2
        return (xp.cos(half) * state - 1j * xp.sin(half) * image).astype(state.dtype)


@dataclass
class PermutationStep:
    order: np.ndarray

    def apply(self, state: Any, angles: Any, xp: Any) -> Any:
        return state[self.order]


Step = SiteStep | DiagonalStep | WordStep | PermutationStep


def word_phases(qubits: int, x: int, z: int) -> ComplexArray:
    parity = np.bitwise_count(np.arange(1 << qubits) & z) % 2
    return np.asarray(1j ** (x & z).bit_count() * (1.0 - 2.0 * parity), dtype=np.complex128)


def compile_circuit(circuit: Circuit) -> list[list[Step]]:
    qubits = circuit.qubits
    rotation = 0
    program: list[list[Step]] = []
    for layer in circuit.layers:
        steps: list[Step] = []
        for gate in layer:
            if isinstance(gate, Hadamard):
                _site_step(steps, gate.qubit).factors.append((None, -1))
            elif isinstance(gate, Rotation) and len(gate.axis) == 1:
                qubit, symbol = gate.axis[0]
                _site_step(steps, qubit).factors.append((PAULI[symbol], rotation))
            elif isinstance(gate, Cz):
                signs = 1 - 2 * (_bit(qubits, gate.a) & _bit(qubits, gate.b))
                step = _diagonal_step(steps, qubits)
                step.signs = step.signs * signs
            elif isinstance(gate, Cx):
                order = np.arange(1 << qubits) ^ (_bit(qubits, gate.control) << gate.target)
                steps.append(PermutationStep(order))
            elif isinstance(gate, Rotation):
                x, z = gate.masks
                if x == 0:
                    sign = word_phases(qubits, x, z).real
                    _diagonal_step(steps, qubits).rotations.append((sign, rotation))
                else:
                    steps.append(WordStep(x, word_phases(qubits, x, z), rotation))
            rotation += isinstance(gate, Rotation)
        program.append(steps)
    return program


def _site_step(steps: list[Step], qubit: int) -> SiteStep:
    for step in reversed(steps):
        if not isinstance(step, SiteStep):
            break
        if step.qubit == qubit:
            return step
    steps.append(SiteStep(qubit))
    found = steps[-1]
    assert isinstance(found, SiteStep)
    return found


def _diagonal_step(steps: list[Step], qubits: int) -> DiagonalStep:
    if steps and isinstance(steps[-1], DiagonalStep):
        return steps[-1]
    step = DiagonalStep(qubits, np.ones(1 << qubits, dtype=np.int8))
    steps.append(step)
    return step


def _evolve(program: list[list[Step]], angles: Any, state: Any, xp: Any) -> Any:
    for steps in program:

        def run(current: Any, values: Any, steps: list[Step] = steps) -> Any:
            for step in steps:
                current = step.apply(current, values, xp)
            return current

        state = jax.checkpoint(run)(state, angles) if xp is jnp else run(state, angles)
    return state


def _masks(word: str) -> tuple[int, int]:
    x = sum(1 << q for q, symbol in enumerate(word) if symbol in "XY")
    z = sum(1 << q for q, symbol in enumerate(word) if symbol in "YZ")
    return x, z


def _expectation(state: Any, observable: ObservableTerms, qubits: int, xp: Any) -> Any:
    total = 0.0
    diagonal = np.zeros(1 << qubits)
    for word, weight in observable:
        x, z = _masks(word)
        if x == 0:
            diagonal += weight * word_phases(qubits, x, z).real
            continue
        image = (state * xp.asarray(word_phases(qubits, x, z), dtype=state.dtype))[
            np.arange(1 << qubits) ^ x
        ]
        total = total + weight * xp.sum(xp.conj(state) * image).real
    probabilities = state.real**2 + state.imag**2
    return total + xp.sum(probabilities * xp.asarray(diagonal, dtype=probabilities.dtype))


def zero_state(qubits: int) -> ComplexArray:
    state = np.zeros(1 << qubits, dtype=np.complex128)
    state[0] = 1.0
    return state


def exact_state(circuit: BoundCircuit, initial: ComplexArray | None = None) -> ComplexArray:
    if circuit.qubits > ORACLE_LIMIT:
        raise ValueError(f"exact simulation stops at {ORACLE_LIMIT} qubits")
    start = zero_state(circuit.qubits) if initial is None else initial
    return np.asarray(_evolve(compile_circuit(circuit.circuit), circuit.angles, start, np))


def exact_value(
    circuit: BoundCircuit, observable: ObservableTerms, initial: ComplexArray | None = None
) -> float:
    state = exact_state(circuit, initial)
    return float(_expectation(state, observable, circuit.qubits, np))


def batched_model(
    circuit: Circuit, observable: ObservableTerms, dtype: Any = jnp.complex128
) -> Callable[..., jax.Array]:
    program = compile_circuit(circuit)
    table = circuit.angle_table

    def single(parameters: Any, features: Any, state: Any) -> Any:
        angles = table.evaluate(parameters, features, jnp)
        final = _evolve(program, angles, state.astype(dtype), jnp)
        return _expectation(final, observable, circuit.qubits, jnp)

    def evaluate(parameters: Any, features: Any, states: Any = None) -> jax.Array:
        if states is None:
            start = jnp.asarray(zero_state(circuit.qubits), dtype=dtype)
            return jax.vmap(single, in_axes=(None, 0, None))(parameters, features, start)
        return jax.vmap(single, in_axes=(None, 0, 0))(parameters, features, states)

    return evaluate


def evaluate_batch(
    circuit: Circuit,
    observable: ObservableTerms,
    parameters: FloatArray,
    features: FloatArray,
    states: ComplexArray | None = None,
    chunk: int = 16,
) -> FloatArray:
    model = jax.jit(batched_model(circuit, observable))
    count = len(features)
    rows = np.arange(-(-count // chunk) * chunk) % count
    blocks = [
        model(parameters, features[block], None if states is None else states[block])
        for block in rows.reshape(-1, chunk)
    ]
    return np.concatenate([np.asarray(values) for values in blocks])[:count]


def reuse_compilations(directory: Path) -> None:
    jax.config.update("jax_compilation_cache_dir", str(directory.resolve()))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
