from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

from certified_circuits.circuits import ComplexArray, FloatArray
from certified_circuits.data.base import Dataset, MpsTensors, Split, normalize, split_vector

FIELD_POINTS = 80
CRITICAL_GAP = 0.1
EXACT_LIMIT = 16
DMRG_BOND = 32

PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]])
PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]])


def transverse_fields() -> FloatArray:
    half = FIELD_POINTS // 2
    ordered = np.linspace(0.0, 1.0 - CRITICAL_GAP, half)
    trivial = np.linspace(1.0 + CRITICAL_GAP, 2.0, half)
    fields: FloatArray = np.concatenate([ordered, trivial]).astype(np.float64)
    return fields


def hamiltonian(qubits: int, field: float) -> csr_matrix:
    size = 1 << qubits
    index = np.arange(size)

    def sign(site: int) -> FloatArray:
        signs: FloatArray = np.where((index >> site) & 1, -1.0, 1.0)
        return signs

    terms = [(1 << (i + 1), -sign(i) * sign(i + 2)) for i in range(qubits - 2)]
    terms += [(1, -sign(1)), (1 << (qubits - 1), -sign(qubits - 2))]
    terms += [(1 << site, np.full(size, -field)) for site in range(qubits)]
    rows = np.tile(index, len(terms))
    columns = np.concatenate([index ^ flip for flip, _ in terms])
    values = np.concatenate([weights for _, weights in terms])
    return csr_matrix((values, (rows, columns)), shape=(size, size))


def exact_ground_state(qubits: int, field: float) -> MpsTensors:
    start = np.full(1 << qubits, 1.0 / np.sqrt(1 << qubits))
    _, vectors = eigsh(hamiltonian(qubits, field), k=1, which="SA", v0=start, tol=1e-10)
    return split_vector(vectors[:, 0].astype(np.complex128), qubits, cutoff=1e-10)


def operator_tensors(qubits: int, field: float) -> list[FloatArray]:
    identity = np.eye(2)
    bulk = np.zeros((4, 4, 2, 2))
    bulk[0, 0] = bulk[3, 3] = identity
    bulk[0, 1] = -PAULI_Z
    bulk[1, 2] = PAULI_X
    bulk[2, 3] = PAULI_Z
    bulk[0, 3] = -field * PAULI_X
    first = bulk[0].copy()
    first[2] = -PAULI_X
    last = bulk[:, 3].copy()
    last[1] = PAULI_X
    return [first, *(bulk.copy() for _ in range(qubits - 2)), last]


def dmrg_ground_state(qubits: int, field: float) -> MpsTensors:
    import quimb.tensor as qtn

    operator = qtn.MatrixProductOperator(operator_tensors(qubits, field), shape="lrud")
    solver = qtn.DMRG2(operator, bond_dims=[8, 16, DMRG_BOND], cutoffs=1e-12)
    solver.solve(tol=1e-9, max_sweeps=20, verbosity=0)
    solver.state.permute_arrays("lpr")
    arrays = [np.asarray(tensor, dtype=np.complex128) for tensor in solver.state.arrays]
    arrays[0] = arrays[0].reshape(1, 2, -1)
    arrays[-1] = arrays[-1].reshape(-1, 2, 1)
    return normalize(arrays)


def _load(path: Path) -> list[MpsTensors]:
    with np.load(path) as archive:
        points, qubits = int(archive["points"]), int(archive["qubits"])
        return [[archive[f"{p}_{q}"] for q in range(qubits)] for p in range(points)]


def ground_states(qubits: int, cache: Path | None = None) -> list[MpsTensors]:
    path = None if cache is None else cache / f"cluster_{qubits}.npz"
    if path is not None and path.exists():
        return _load(path)
    solve = exact_ground_state if qubits <= EXACT_LIMIT else dmrg_ground_state
    states = [solve(qubits, float(field)) for field in transverse_fields()]
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors = {f"{p}_{q}": t for p, state in enumerate(states) for q, t in enumerate(state)}
        sizes = {"points": np.array(len(states)), "qubits": np.array(qubits)}
        with path.open("wb") as stream:
            np.savez(stream, allow_pickle=False, **sizes, **tensors)
    return states


def cluster_phases(qubits: int, cache: Path | None = None) -> Dataset:
    fields = transverse_fields()
    states = ground_states(qubits, cache)
    labels = np.where(fields < 1.0, 1, -1)

    def select(offset: int) -> Split:
        chosen = range(offset, len(fields), 2)
        return Split(np.zeros((len(chosen), 1)), labels[list(chosen)], [states[i] for i in chosen])

    return Dataset("cluster", select(0), select(1))


def local_energy(state: ComplexArray, qubits: int, field: float) -> float:
    return float(np.vdot(state, hamiltonian(qubits, field) @ state).real)
