from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from certified_circuits.analysis.growth import fit_growth
from certified_circuits.baselines import FourierSurrogate, classical_accuracies, magnetization
from certified_circuits.certify import Budget, certify_batch
from certified_circuits.circuits import pauli_z
from certified_circuits.data.base import contract, split_vector
from certified_circuits.data.cluster import (
    cluster_phases,
    dmrg_ground_state,
    exact_ground_state,
    local_energy,
    transverse_fields,
)
from certified_circuits.data.digits import digits38
from certified_circuits.data.manifold import hidden_manifold
from certified_circuits.models.controls import resampled
from certified_circuits.models.qcnn import qcnn
from certified_circuits.models.registry import FamilyName, build_model
from certified_circuits.models.reupload import entangling_pairs, reupload
from certified_circuits.models.zz_map import with_products
from certified_circuits.oracle import evaluate_batch, exact_state, exact_value
from certified_circuits.train import ModelLibrary, ModelSpec


def test_varying_reach_follows_the_layer() -> None:
    reaches = [(b - a) % 12 for a, b in (entangling_pairs("varying", 12, k)[0] for k in range(6))]
    assert reaches == [1, 2, 3, 4, 5, 1]


def test_zz_map_adds_products_of_neighbours() -> None:
    row = np.array([0.5, 1.0, 2.0])
    expected = [(np.pi - 0.5) * (np.pi - 1.0), (np.pi - 1.0) * (np.pi - 2.0)]
    np.testing.assert_allclose(with_products(row)[3:], expected)


def test_qcnn_parameters_do_not_depend_on_size() -> None:
    assert qcnn(8).parameter_count == qcnn(64).parameter_count == 30
    with pytest.raises(ValueError, match="multiple of 8"):
        qcnn(12)


@pytest.mark.parametrize(
    "family", ["reupload-ring", "reupload-varying", "zz-map", "zz-map-narrow", "qcnn"]
)
def test_batched_oracle_matches_single_evaluations(family: FamilyName) -> None:
    model = build_model(family, 8, 2)
    rng = np.random.default_rng(0)
    parameters = model.initial_parameters(rng)
    features = model.prepare(rng.normal(size=(3, 8)))
    batch = evaluate_batch(model.circuit, model.observable, parameters, features)
    single = [
        exact_value(model.circuit.bind(parameters, row), model.observable) for row in features
    ]
    np.testing.assert_allclose(batch, single, atol=1e-12)


def test_resampled_circuits_only_reuse_trained_values() -> None:
    source = reupload(4, 3, "ring")
    parameters = source.initial_parameters(np.random.default_rng(0))
    features = np.arange(20.0).reshape(5, 4)
    control = resampled(parameters, features, 4, 3, "ring", 7, 5, count=2, seed=1)
    assert len(control.parameters) == control.model.parameter_count
    assert np.isin(control.parameters, parameters).all()
    assert control.features.shape == (2, 7)


def test_state_splitting_is_exact_and_canonical() -> None:
    rng = np.random.default_rng(0)
    vector = rng.normal(size=32) + 1j * rng.normal(size=32)
    vector /= np.linalg.norm(vector)
    tensors = split_vector(vector, 5)
    np.testing.assert_allclose(abs(np.vdot(contract(tensors), vector)), 1.0, atol=1e-12)
    for tensor in tensors:
        gram = np.einsum("asb,asc->bc", tensor.conj(), tensor)
        np.testing.assert_allclose(gram, np.eye(tensor.shape[2]), atol=1e-12)


def test_splitting_agrees_with_the_certifier_about_qubit_order() -> None:
    model = build_model("qcnn", 8, 3)
    circuit = model.circuit.bind(model.initial_parameters(np.random.default_rng(3)))
    rng = np.random.default_rng(5)
    vector = exact_state(
        build_model("zz-map", 8, 1).circuit.bind(rng.normal(size=24), rng.normal(size=15))
    )
    result = certify_batch(
        [circuit], model.observable, initial_states=[split_vector(vector, 8)], budget=Budget()
    )[0]
    assert (
        abs(result.estimate - exact_value(circuit, model.observable, vector)) <= result.half_width
    )


@pytest.mark.parametrize("field", [0.3, 1.5])
def test_dmrg_and_the_eigensolver_find_the_same_state(field: float) -> None:
    exact = contract(exact_ground_state(10, field))
    approximate = contract(dmrg_ground_state(10, field))
    assert abs(np.vdot(exact, approximate)) == pytest.approx(1.0, abs=1e-6)
    assert local_energy(approximate, 10, field) == pytest.approx(
        local_energy(exact, 10, field), abs=1e-6
    )


def test_cluster_labels_split_at_the_transition() -> None:
    fields = transverse_fields()
    assert len(fields) == 80
    assert np.abs(fields - 1.0).min() >= 0.1 - 1e-12
    data = cluster_phases(8)
    assert len(data.train) == len(data.test) == 40
    assert abs(int(data.train.labels.sum())) == 0


def test_magnetization_matches_the_statevector() -> None:
    tensors = exact_ground_state(6, 0.7)
    vector = contract(tensors)
    index = np.arange(64)
    expected = [np.vdot(vector, vector[index ^ (1 << q)]).real for q in range(6)]
    np.testing.assert_allclose(magnetization(tensors), expected, atol=1e-9)


def test_tasks_have_the_documented_shapes() -> None:
    digits, manifold = digits38(8), hidden_manifold(8)
    assert len(digits.train) + len(digits.test) == 357
    assert np.abs(digits.train.features).max() <= 3.0
    assert len(manifold.train) == 700
    assert abs(int(manifold.train.labels.sum() + manifold.test.labels.sum())) == 0


def test_baselines_and_surrogate_learn_the_digits() -> None:
    data = digits38(8)
    assert min(classical_accuracies(data).values()) > 0.85
    target = np.sin(data.train.features[:, 0])
    surrogate = FourierSurrogate(8).fit(data.train.features, target)
    prediction = surrogate.predict(data.test.features)
    assert np.corrcoef(prediction, np.sin(data.test.features[:, 0]))[0, 1] > 0.9


def test_growth_fits_tell_the_two_laws_apart() -> None:
    sizes = np.array([6, 8, 10, 12, 14])
    assert fit_growth(sizes, np.exp(0.7 * sizes)).exponential_rate == pytest.approx(0.7)
    assert fit_growth(sizes, np.exp(0.7 * sizes)).preferred == "exponential"
    assert fit_growth(sizes, sizes**3.0).polynomial_degree == pytest.approx(3.0)
    assert fit_growth(sizes, sizes**3.0).preferred == "polynomial"


def test_training_is_reproducible_and_stored(tmp_path: Path) -> None:
    spec = ModelSpec(family="reupload-ring", task="digits38", qubits=4, depth=2, steps=30)
    first = ModelLibrary(tmp_path / "a").get(spec)
    second = ModelLibrary(tmp_path / "b").get(spec)
    assert first.parameters == second.parameters
    assert ModelLibrary(tmp_path / "a").load(spec.identity) == first
    assert first.train_accuracy > 0.6


def test_pauli_strings_start_at_qubit_zero() -> None:
    assert pauli_z(4, 1) == "IZII"
