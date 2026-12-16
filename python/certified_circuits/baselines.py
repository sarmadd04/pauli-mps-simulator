from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from certified_circuits.circuits import ComplexArray, FloatArray
from certified_circuits.data.base import Dataset, MpsTensors, Split

FOURIER_FEATURES = 1000
FOURIER_BANDWIDTH = 0.5
RIDGE = 1e-2


def magnetization(tensors: MpsTensors) -> FloatArray:
    count = len(tensors)
    right: list[ComplexArray] = [np.ones((1, 1), dtype=np.complex128)] * (count + 1)
    for site in range(count - 1, -1, -1):
        tensor = tensors[site]
        right[site] = np.einsum("asb,bc,dsc->ad", tensor, right[site + 1], tensor.conj())
    left: ComplexArray = np.ones((1, 1), dtype=np.complex128)
    values = []
    for site, tensor in enumerate(tensors):
        flipped = tensor[:, ::-1, :]
        values.append(np.einsum("ad,asb,bc,dsc->", left, flipped, right[site + 1], tensor.conj()))
        left = np.einsum("ad,asb,dsc->bc", left, tensor, tensor.conj())
    return np.real(np.array(values))


def classical_features(split: Split) -> FloatArray:
    if split.states is None:
        return split.features
    return np.stack([magnetization(state) for state in split.states])


def classical_accuracies(data: Dataset, seed: int = 0) -> dict[str, float]:
    models = {
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "support vector machine": make_pipeline(StandardScaler(), SVC()),
        "random forest": RandomForestClassifier(n_estimators=200, random_state=seed),
    }
    train, test = classical_features(data.train), classical_features(data.test)
    return {
        name: float(model.fit(train, data.train.labels).score(test, data.test.labels))
        for name, model in models.items()
    }


class FourierSurrogate:
    def __init__(self, dimensions: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.frequencies = rng.normal(0.0, FOURIER_BANDWIDTH, (dimensions, FOURIER_FEATURES))
        self.shifts = rng.uniform(0.0, 2 * np.pi, FOURIER_FEATURES)
        self.regression = Ridge(alpha=RIDGE)

    def _lift(self, features: FloatArray) -> FloatArray:
        return np.cos(features @ self.frequencies + self.shifts) * np.sqrt(2 / FOURIER_FEATURES)

    def fit(self, features: FloatArray, outputs: FloatArray) -> FourierSurrogate:
        self.regression.fit(self._lift(features), outputs)
        return self

    def predict(self, features: FloatArray) -> FloatArray:
        return np.asarray(self.regression.predict(self._lift(features)))
