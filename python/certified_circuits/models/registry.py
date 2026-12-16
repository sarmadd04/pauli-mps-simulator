from __future__ import annotations

from typing import Literal

from certified_circuits.models.base import QuantumModel
from certified_circuits.models.qcnn import qcnn
from certified_circuits.models.reupload import reupload
from certified_circuits.models.zz_map import NARROW, zz_map

FamilyName = Literal["reupload-ring", "reupload-varying", "zz-map", "zz-map-narrow", "qcnn"]


def build_model(family: FamilyName, qubits: int, depth: int) -> QuantumModel:
    if family == "reupload-ring":
        return reupload(qubits, depth, "ring")
    if family == "reupload-varying":
        return reupload(qubits, depth, "varying")
    if family == "zz-map":
        return zz_map(qubits, depth)
    if family == "zz-map-narrow":
        return zz_map(qubits, depth, NARROW)
    return qcnn(qubits, depth)
