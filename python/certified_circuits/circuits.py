from __future__ import annotations

from functools import cached_property
from typing import Annotated, Any, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
IntArray = NDArray[np.int64]

PauliString = str
ObservableTerms = list[tuple[PauliString, float]]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Angle(Frozen):
    constant: float = 0.0
    scale: float = 1.0
    parameter: int | None = None
    feature: int | None = None

    @property
    def is_constant(self) -> bool:
        return self.parameter is None and self.feature is None


def fixed(value: float) -> Angle:
    return Angle(constant=value, scale=0.0)


def trainable(parameter: int) -> Angle:
    return Angle(parameter=parameter)


def encoded(feature: int, weight: int | None = None, scale: float = 1.0) -> Angle:
    return Angle(feature=feature, parameter=weight, scale=scale)


class Rotation(Frozen):
    gate: Literal["rotation"] = "rotation"
    axis: tuple[tuple[int, Literal["X", "Y", "Z"]], ...]
    angle: Angle

    @property
    def qubits(self) -> tuple[int, ...]:
        return tuple(qubit for qubit, _ in self.axis)

    @property
    def masks(self) -> tuple[int, int]:
        x = sum(1 << qubit for qubit, symbol in self.axis if symbol in "XY")
        z = sum(1 << qubit for qubit, symbol in self.axis if symbol in "YZ")
        return x, z


class Cz(Frozen):
    gate: Literal["cz"] = "cz"
    a: int
    b: int

    @property
    def qubits(self) -> tuple[int, ...]:
        return (self.a, self.b)


class Cx(Frozen):
    gate: Literal["cx"] = "cx"
    control: int
    target: int

    @property
    def qubits(self) -> tuple[int, ...]:
        return (self.control, self.target)


class Hadamard(Frozen):
    gate: Literal["h"] = "h"
    qubit: int

    @property
    def qubits(self) -> tuple[int, ...]:
        return (self.qubit,)


Gate = Annotated[Rotation | Cz | Cx | Hadamard, Field(discriminator="gate")]


def rx(qubit: int, angle: Angle) -> Rotation:
    return Rotation(axis=((qubit, "X"),), angle=angle)


def ry(qubit: int, angle: Angle) -> Rotation:
    return Rotation(axis=((qubit, "Y"),), angle=angle)


def rz(qubit: int, angle: Angle) -> Rotation:
    return Rotation(axis=((qubit, "Z"),), angle=angle)


def rzz(a: int, b: int, angle: Angle) -> Rotation:
    return Rotation(axis=((a, "Z"), (b, "Z")), angle=angle)


class Circuit(Frozen):
    qubits: int = Field(ge=1, le=64)
    layers: tuple[tuple[Gate, ...], ...]

    @model_validator(mode="after")
    def check_qubits(self) -> Self:
        for gate in self.gates:
            if len(set(gate.qubits)) != len(gate.qubits) or len(gate.qubits) not in (1, 2):
                raise ValueError("gates act on one or two distinct qubits")
            if not all(0 <= qubit < self.qubits for qubit in gate.qubits):
                raise ValueError("a gate acts outside the circuit")
        return self

    @property
    def gates(self) -> list[Any]:
        return [gate for layer in self.layers for gate in layer]

    @property
    def depth(self) -> int:
        return len(self.layers)

    @cached_property
    def rotations(self) -> list[Rotation]:
        return [gate for gate in self.gates if isinstance(gate, Rotation)]

    @cached_property
    def angle_table(self) -> AngleTable:
        return AngleTable.build([rotation.angle for rotation in self.rotations])

    @cached_property
    def parameter_count(self) -> int:
        return 1 + max((r.angle.parameter or 0 for r in self.rotations), default=-1)

    def bind(
        self, parameters: FloatArray | None = None, features: FloatArray | None = None
    ) -> BoundCircuit:
        return BoundCircuit(self, self.angle_table.evaluate(parameters, features))


class AngleTable:
    def __init__(
        self, constant: FloatArray, scale: FloatArray, parameter: IntArray, feature: IntArray
    ) -> None:
        self.constant = constant
        self.scale = scale
        self.parameter = parameter
        self.feature = feature

    @classmethod
    def build(cls, angles: list[Angle]) -> AngleTable:
        return cls(
            np.array([a.constant for a in angles], dtype=np.float64),
            np.array([a.scale for a in angles], dtype=np.float64),
            np.array([0 if a.parameter is None else a.parameter + 1 for a in angles], np.int64),
            np.array([0 if a.feature is None else a.feature + 1 for a in angles], np.int64),
        )

    def evaluate(self, parameters: Any, features: Any, xp: Any = np) -> Any:
        def padded(values: Any) -> Any:
            one = xp.ones(1) if values is None else xp.ones(1, dtype=values.dtype)
            return one if values is None else xp.concatenate([one, values])

        weights = padded(parameters)[self.parameter]
        inputs = padded(features)[self.feature]
        return self.constant.astype(weights.dtype) + self.scale.astype(weights.dtype) * (
            weights * inputs
        )


class BoundCircuit:
    def __init__(self, circuit: Circuit, angles: FloatArray) -> None:
        if len(angles) != len(circuit.rotations):
            raise ValueError("one angle is needed per rotation")
        self.circuit = circuit
        self.angles = np.asarray(angles, dtype=np.float64)

    @property
    def qubits(self) -> int:
        return self.circuit.qubits

    def payload(self) -> dict[str, Any]:
        angles = iter(self.angles.tolist())
        layers = []
        for layer in self.circuit.layers:
            gates: list[dict[str, Any]] = []
            for gate in layer:
                if isinstance(gate, Rotation):
                    x, z = gate.masks
                    axis = {"x": x, "z": z}
                    gates.append({"gate": "rotation", "axis": axis, "angle": next(angles)})
                else:
                    gates.append(gate.model_dump())
            layers.append(gates)
        return {"qubits": self.circuit.qubits, "layers": layers}


def pauli_z(qubits: int, position: int) -> PauliString:
    return "".join("Z" if q == position else "I" for q in range(qubits))


def average_z(qubits: int, positions: list[int]) -> ObservableTerms:
    return [(pauli_z(qubits, position), 1.0 / len(positions)) for position in positions]
