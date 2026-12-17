from __future__ import annotations

import copy
from typing import cast

import certified_circuits
import numpy as np
import pytest
from certified_circuits.certify import (
    METHODS,
    Budget,
    MethodName,
    Settings,
    certify_batch,
    certify_fixed,
    half_width,
)
from certified_circuits.circuits import Circuit
from certified_circuits.data.base import split_vector
from certified_circuits.models.controls import randomized
from certified_circuits.models.reupload import reupload
from certified_circuits.oracle import exact_value
from certified_circuits.random_instances import random_instance
from hypothesis import given, settings
from hypothesis import strategies as st


@given(st.integers(0, 2**31))
@settings(max_examples=150, deadline=None)
def test_random_certificates_contain_the_exact_value(seed: int) -> None:
    instance = random_instance(seed, maximum_qubits=8)
    result = instance.solve()
    assert abs(result.estimate - instance.exact()) <= result.half_width


def ring(count: int) -> tuple[list[certified_circuits.BoundCircuit], list[tuple[str, float]]]:
    model = reupload(6, 4, "ring")
    inputs = np.random.default_rng(1).normal(size=(count, 6))
    control = randomized(model, inputs, seed=2)
    circuits = [model.circuit.bind(control.parameters, row) for row in control.features]
    return circuits, model.observable


def comparable(result: certified_circuits.Result) -> dict[str, object]:
    return result.model_dump(exclude={"cpu_seconds"})


def test_results_do_not_depend_on_the_number_of_workers() -> None:
    circuits, observable = ring(6)
    runs = [certify_batch(circuits, observable, workers=workers) for workers in (1, 4, 1)]
    reference = [comparable(result) for result in runs[0]]
    assert all([comparable(result) for result in run] == reference for run in runs[1:])


@pytest.mark.parametrize("method", METHODS)
def test_every_method_can_be_forced(method: MethodName) -> None:
    circuits, observable = ring(2)
    chosen = Settings(max_bond=4, cutoff=1e-2)
    for circuit, result in zip(
        circuits, certify_fixed(circuits, observable, chosen, method), strict=True
    ):
        assert abs(result.estimate - exact_value(circuit, observable)) <= result.half_width


def test_the_planner_can_aim_at_a_width() -> None:
    circuits, observable = ring(3)
    for result in certify_batch(circuits, observable, budget=Budget(goal=half_width(0.01))):
        assert result.half_width <= 0.01


def test_saved_certificates_are_checked_against_their_ledger() -> None:
    circuits, observable = ring(1)
    certificate = certified_circuits.certify(circuits[0], observable).certificate
    assert certificate is not None
    certified_circuits.verify(certificate)
    tampered = copy.deepcopy(certificate)
    tampered["half_width"] = cast(float, tampered["half_width"]) * 0.5
    with pytest.raises(ValueError, match="certificate"):
        certified_circuits.verify(tampered)


def test_an_initial_state_is_respected() -> None:
    circuits, observable = ring(1)
    rng = np.random.default_rng(4)
    vector = rng.normal(size=64) + 1j * rng.normal(size=64)
    vector /= np.linalg.norm(vector)
    result = certified_circuits.certify(
        circuits[0],
        observable,
        initial_state=split_vector(vector, 6),
        budget=Budget(goal=half_width(0.05)),
    )
    assert abs(result.estimate - exact_value(circuits[0], observable, vector)) <= result.half_width


def test_non_finite_angles_never_produce_a_label() -> None:
    circuits, observable = ring(1)
    circuits[0].angles[0] = np.nan
    with pytest.raises(ValueError, match=r".+"):
        certified_circuits.certify(circuits[0], observable)


def test_circuits_survive_a_round_trip_through_json() -> None:
    circuit = reupload(5, 2, "varying").circuit
    assert Circuit.model_validate_json(circuit.model_dump_json()) == circuit


@pytest.mark.parametrize("patience", [0.0, 1.0, 1e9])
def test_patience_changes_the_cost_but_never_the_truth(patience: float) -> None:
    circuits, observable = ring(6)
    budget = Budget(goal=half_width(0.05), patience=patience)
    for circuit, result in zip(
        circuits, certify_batch(circuits, observable, budget=budget), strict=True
    ):
        assert result.half_width <= 0.05
        assert abs(result.estimate - exact_value(circuit, observable)) <= result.half_width
