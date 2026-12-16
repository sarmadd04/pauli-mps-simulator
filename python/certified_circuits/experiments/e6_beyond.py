from __future__ import annotations

from pathlib import Path

import polars as pl

from certified_circuits.analysis.bootstrap import bootstrap
from certified_circuits.certify import Budget, certify_batch
from certified_circuits.data.cluster import cluster_phases, transverse_fields
from certified_circuits.experiments.base import Context, Experiment, Frozen, Summary
from certified_circuits.models.qcnn import qcnn
from certified_circuits.plotting import SERIES, panels, save
from certified_circuits.train import ModelSpec


class BeyondConfig(Frozen):
    trained_qubits: int = 16
    stages: int = 3
    qubits: tuple[int, ...] = (16, 32, 64)
    seeds: int = 3
    inputs: int = 40
    seconds: float = 60.0
    steps: int = 250


class BeyondJob(Frozen):
    model: ModelSpec
    qubits: int
    inputs: int
    seconds: float


class Beyond(Experiment[BeyondConfig, BeyondJob]):
    name = "E6"
    config_type = BeyondConfig

    def models(self, config: BeyondConfig) -> list[ModelSpec]:
        return [
            ModelSpec(
                family="qcnn",
                task="cluster",
                qubits=config.trained_qubits,
                depth=config.stages,
                seed=seed,
                steps=config.steps,
            )
            for seed in range(config.seeds)
        ]

    def jobs(self, config: BeyondConfig) -> list[BeyondJob]:
        return [
            BeyondJob(model=spec, qubits=qubits, inputs=config.inputs, seconds=config.seconds)
            for qubits in config.qubits
            for spec in self.models(config)
        ]

    def execute(self, job: BeyondJob, context: Context) -> pl.DataFrame:
        trained = context.library.get(job.model)
        model = qcnn(job.qubits, job.model.depth)
        split = cluster_phases(job.qubits, context.store.cache).test.take(job.inputs)
        circuit = model.circuit.bind(trained.weights)
        results = certify_batch(
            [circuit] * len(split),
            model.observable,
            budget=Budget(seconds=job.seconds),
            initial_states=split.states,
            workers=context.workers,
        )
        fields = transverse_fields()[1::2]
        return pl.DataFrame(
            [
                {
                    "qubits": job.qubits,
                    "seed": job.model.seed,
                    "field": float(field),
                    "target": int(target),
                    "label": result.label,
                    "estimate": result.estimate,
                    "half_width": result.half_width,
                    "modeled_seconds": result.modeled_seconds,
                    "cpu_seconds": result.cpu_seconds,
                }
                for field, target, result in zip(fields, split.labels, results, strict=False)
            ],
            schema_overrides={"label": pl.Int8},
            infer_schema_length=None,
        )

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        summary: Summary = {}
        for (qubits,), group in sorted(metrics.group_by(["qubits"])):
            certified = group.filter(pl.col("label").is_not_null())
            summary[str(qubits)] = {
                "inputs": len(group),
                "certified": len(certified),
                "certified_fraction": round(len(certified) / len(group), 4),
                "correct_among_certified": (
                    round(float((certified["label"] == certified["target"]).to_numpy().mean()), 4)
                    if len(certified)
                    else None
                ),
                "cpu_seconds": bootstrap(group["cpu_seconds"].to_numpy()),
            }
        return summary

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        sizes = sorted(metrics["qubits"].unique())
        figure, axes = panels(1, len(sizes), 3.8 * len(sizes), 3.3)
        for panel, qubits in zip(axes, sizes, strict=True):
            group = metrics.filter((pl.col("qubits") == qubits) & (pl.col("seed") == 0))
            for slot, decided in enumerate((True, False)):
                points = group.filter(pl.col("label").is_not_null() == decided)
                panel.errorbar(
                    points["field"],
                    points["estimate"],
                    yerr=points["half_width"],
                    fmt="o",
                    markersize=4,
                    color=SERIES[slot],
                    elinewidth=1.4,
                    label="certified" if decided else "undecided",
                )
            panel.axhline(0.0, color="#666666", linewidth=1.0)
            panel.axvline(1.0, color="#666666", linewidth=1.0, dashes=(5, 3))
            panel.set_title(f"{qubits} qubits")
            panel.set_xlabel("transverse field")
            panel.legend(fontsize=8)
        axes[0].set_ylabel("certified interval of the output")
        save(figure, metrics, directory, "e6_beyond")
