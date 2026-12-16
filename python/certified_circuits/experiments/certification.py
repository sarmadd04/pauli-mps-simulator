from __future__ import annotations

import numpy as np
import polars as pl

from certified_circuits.certify import Budget, certify_batch
from certified_circuits.circuits import BoundCircuit
from certified_circuits.data.base import Split
from certified_circuits.experiments.base import Context
from certified_circuits.train import ModelSpec, TrainedModel, classify, predict


def bind_all(spec: ModelSpec, weights: np.ndarray, split: Split) -> list[BoundCircuit]:
    model = spec.build()
    return [model.circuit.bind(weights, row) for row in model.prepare(split.features)]


def certify_model(
    trained: TrainedModel, split: Split, budget: Budget, context: Context
) -> pl.DataFrame:
    spec = trained.spec
    model = spec.build()
    results = certify_batch(
        bind_all(spec, trained.weights, split),
        model.observable,
        budget=budget,
        initial_states=split.states,
        workers=context.workers,
    )
    exact = predict(model, trained.weights, split)
    return pl.DataFrame(
        [
            {
                "input": index,
                "exact": value,
                "target": int(target),
                "label": result.label,
                "estimate": result.estimate,
                "half_width": result.half_width,
                "levels": result.levels,
                "meeting_layer": result.meeting_layer,
                "modeled_seconds": result.modeled_seconds,
                "cpu_seconds": result.cpu_seconds,
                "violated": abs(result.estimate - value) > result.half_width,
                **result.cost,
            }
            for index, (value, target, result) in enumerate(
                zip(exact.tolist(), split.labels, results, strict=True)
            )
        ],
        schema_overrides={"label": pl.Int8, "meeting_layer": pl.Int64},
        infer_schema_length=None,
    )


def agreement(labels: np.ndarray, values: np.ndarray) -> float:
    return float(np.mean(classify(labels) == classify(values)))
