from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from certified_circuits.circuits import ComplexArray, FloatArray, IntArray

MpsTensors = list[ComplexArray]


@dataclass(frozen=True)
class Split:
    features: FloatArray
    labels: IntArray
    states: list[MpsTensors] | None = None

    def __len__(self) -> int:
        return len(self.labels)

    def take(self, count: int) -> Split:
        states = None if self.states is None else self.states[:count]
        return Split(self.features[:count], self.labels[:count], states)

    def state_vectors(self) -> ComplexArray | None:
        if self.states is None:
            return None
        return np.stack([contract(state) for state in self.states])


@dataclass(frozen=True)
class Dataset:
    name: str
    train: Split
    test: Split


def contract(tensors: MpsTensors) -> ComplexArray:
    state = np.ones((1, 1), dtype=np.complex128)
    for tensor in tensors:
        left, _, right = tensor.shape
        extended = np.einsum("rl,lsc->src", state, tensor).reshape(-1, right)
        assert state.shape[1] == left
        state = extended
    return state[:, 0]


def split_vector(state: ComplexArray, qubits: int, cutoff: float = 1e-13) -> MpsTensors:
    remainder = state.reshape(1, -1)
    tensors = []
    for site in range(qubits - 1):
        rows = remainder.shape[0]
        matrix = _expose_low_bit(remainder, rows)
        u, s, v = np.linalg.svd(matrix, full_matrices=False)
        kept = max(1, int(np.sum(s > cutoff * s[0])))
        tensors.append(u[:, :kept].reshape(rows, 2, kept))
        remainder = s[:kept, None] * v[:kept]
        assert remainder.shape[1] == 1 << (qubits - site - 1)
    tensors.append(remainder.reshape(remainder.shape[0], 2, 1))
    return normalize(tensors)


def _expose_low_bit(remainder: ComplexArray, rows: int) -> ComplexArray:
    return remainder.reshape(rows, -1, 2).transpose(0, 2, 1).reshape(2 * rows, -1)


def normalize(tensors: MpsTensors) -> MpsTensors:
    canonical: MpsTensors = []
    carry = np.ones((1, 1), dtype=np.complex128)
    for tensor in tensors:
        merged = np.einsum("ab,bsc->asc", carry, tensor)
        left, _, right = merged.shape
        q, carry = np.linalg.qr(merged.reshape(2 * left, right))
        canonical.append(q.reshape(left, 2, -1))
    canonical[-1] = canonical[-1] * (carry[0, 0] / abs(carry[0, 0]))
    return canonical
