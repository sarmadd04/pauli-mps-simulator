from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from pydantic import BaseModel, ConfigDict

from certified_circuits.circuits import FloatArray
from certified_circuits.data.base import Dataset, Split
from certified_circuits.data.registry import TaskName, load_task
from certified_circuits.models.base import QuantumModel
from certified_circuits.models.registry import FamilyName, build_model
from certified_circuits.oracle import batched_model, evaluate_batch

STATE_BUDGET = 1 << 18


class ModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    family: FamilyName
    task: TaskName
    qubits: int
    depth: int
    seed: int = 0
    steps: int = 250
    batch: int = 32
    learning_rate: float = 0.03

    @property
    def identity(self) -> str:
        stem = f"{self.family}_{self.task}_q{self.qubits}_d{self.depth}_s{self.seed}"
        return stem if self.steps == 250 else f"{stem}_t{self.steps}"

    def build(self) -> QuantumModel:
        return build_model(self.family, self.qubits, self.depth)

    def dataset(self, cache: Path | None = None) -> Dataset:
        return load_task(self.task, self.qubits, cache)


class TrainedModel(BaseModel):
    model_config = ConfigDict(frozen=True)

    spec: ModelSpec
    parameters: list[float]
    train_accuracy: float
    test_accuracy: float
    final_loss: float
    initial_gradient_variance: float
    seconds: float

    @property
    def weights(self) -> FloatArray:
        return np.array(self.parameters)


def classify(values: FloatArray) -> np.ndarray:
    return np.where(values > 0.0, 1, -1)


def predict(model: QuantumModel, parameters: FloatArray, split: Split) -> FloatArray:
    return evaluate_batch(
        model.circuit,
        model.observable,
        parameters,
        model.prepare(split.features),
        split.state_vectors(),
    )


def train_model(spec: ModelSpec, cache: Path | None = None) -> TrainedModel:
    started = time.perf_counter()
    model, data = spec.build(), spec.dataset(cache)
    features = np.asarray(model.prepare(data.train.features), dtype=np.float32)
    labels = data.train.labels.astype(np.float32)
    vectors = data.train.state_vectors()
    states = None if vectors is None else vectors.astype(np.complex64)
    evaluate = batched_model(model.circuit, model.observable, jnp.complex64)
    micro = max(1, min(spec.batch, STATE_BUDGET >> spec.qubits))

    def loss(parameters: Any, rows: Any, targets: Any, starts: Any) -> Any:
        return jnp.mean((evaluate(parameters, rows, starts) - targets) ** 2)

    gradient = jax.jit(jax.value_and_grad(loss))

    def batch_gradient(parameters: Any, chosen: np.ndarray) -> tuple[float, Any]:
        total, summed = 0.0, jnp.zeros_like(parameters)
        for start in range(0, len(chosen), micro):
            part = chosen[start : start + micro]
            starts = None if states is None else states[part]
            value, slope = gradient(parameters, features[part], labels[part], starts)
            share = len(part) / len(chosen)
            total, summed = total + share * float(value), summed + share * slope
        return total, summed

    rng = np.random.default_rng(spec.seed)
    parameters = jnp.asarray(model.initial_parameters(rng), dtype=jnp.float32)
    optimizer = optax.adam(spec.learning_rate)
    optimizer_state = optimizer.init(parameters)
    recent: list[float] = []
    variance = float("nan")
    size = min(spec.batch, len(labels)) // micro * micro
    for step in range(spec.steps):
        chosen = rng.choice(len(labels), size=size, replace=False)
        value, slope = batch_gradient(parameters, chosen)
        if not np.isfinite(value):
            raise FloatingPointError(f"training diverged at step {step}")
        if step == 0:
            variance = float(jnp.var(slope))
        updates, optimizer_state = optimizer.update(slope, optimizer_state)
        parameters = optax.apply_updates(parameters, updates)
        recent = [*recent[-19:], value]

    weights = np.asarray(parameters, dtype=np.float64)
    accuracies = [
        float(np.mean(classify(predict(model, weights, split)) == split.labels))
        for split in (data.train, data.test)
    ]
    return TrainedModel(
        spec=spec,
        parameters=weights.tolist(),
        train_accuracy=accuracies[0],
        test_accuracy=accuracies[1],
        final_loss=float(np.mean(recent)),
        initial_gradient_variance=variance,
        seconds=time.perf_counter() - started,
    )


class ModelLibrary:
    def __init__(self, root: Path, cache: Path | None = None) -> None:
        self.root = root
        self.cache = cache

    def path(self, spec: ModelSpec) -> Path:
        return self.root / f"{spec.identity}.json"

    def get(self, spec: ModelSpec) -> TrainedModel:
        path = self.path(spec)
        if path.exists():
            stored = TrainedModel.model_validate_json(path.read_text())
            if stored.spec == spec:
                return stored
        trained = train_model(spec, self.cache)
        self.root.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        partial.write_text(json.dumps(trained.model_dump(mode="json")) + "\n")
        partial.replace(path)
        return trained

    def load(self, identity: str) -> TrainedModel:
        return TrainedModel.model_validate_json((self.root / f"{identity}.json").read_text())
