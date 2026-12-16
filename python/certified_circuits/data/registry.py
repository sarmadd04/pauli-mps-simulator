from __future__ import annotations

from pathlib import Path
from typing import Literal

from certified_circuits.data.base import Dataset
from certified_circuits.data.cluster import cluster_phases
from certified_circuits.data.digits import digits38
from certified_circuits.data.manifold import hidden_manifold

TaskName = Literal["digits38", "manifold", "cluster"]


def load_task(name: TaskName, qubits: int, cache: Path | None = None) -> Dataset:
    if name == "digits38":
        return digits38(qubits)
    if name == "manifold":
        return hidden_manifold(qubits)
    return cluster_phases(qubits, cache)
