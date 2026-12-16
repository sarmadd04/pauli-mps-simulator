from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from certified_circuits.analysis.bootstrap import bootstrap
from certified_circuits.certify import METHODS, MethodName, Settings, certify_fixed
from certified_circuits.experiments.base import Context, Experiment, Frozen, Summary
from certified_circuits.experiments.certification import bind_all
from certified_circuits.models.reupload import Topology
from certified_circuits.plotting import SERIES, panels, save
from certified_circuits.train import ModelSpec, predict

LABELS: dict[MethodName, str] = {
    "state_only": "state only",
    "operator_only": "operator only",
    "meet_in_the_middle": "meet in the middle",
    "product": "product certificate",
}


class ReferenceCircuit(Frozen):
    topology: Topology
    depth: int
    max_bond: int
    cutoff: float


class ReferenceConfig(Frozen):
    circuits: tuple[ReferenceCircuit, ...] = (
        ReferenceCircuit(topology="ring", depth=10, max_bond=16, cutoff=1e-3),
        ReferenceCircuit(topology="varying", depth=6, max_bond=16, cutoff=3e-3),
    )
    qubits: int = 12
    inputs: int = 32
    steps: int = 250


class ReferenceJob(Frozen):
    model: ModelSpec
    max_bond: int
    cutoff: float
    inputs: int


class Reference(Experiment[ReferenceConfig, ReferenceJob]):
    name = "E8"
    config_type = ReferenceConfig

    def models(self, config: ReferenceConfig) -> list[ModelSpec]:
        return [job.model for job in self.jobs(config)]

    def jobs(self, config: ReferenceConfig) -> list[ReferenceJob]:
        return [
            ReferenceJob(
                model=ModelSpec.model_validate(
                    {
                        "family": f"reupload-{circuit.topology}",
                        "task": "digits38",
                        "qubits": config.qubits,
                        "depth": circuit.depth,
                        "steps": config.steps,
                    }
                ),
                max_bond=circuit.max_bond,
                cutoff=circuit.cutoff,
                inputs=config.inputs,
            )
            for circuit in config.circuits
        ]

    def execute(self, job: ReferenceJob, context: Context) -> pl.DataFrame:
        trained = context.library.get(job.model)
        model = job.model.build()
        split = job.model.dataset().test.take(job.inputs)
        circuits = bind_all(job.model, trained.weights, split)
        exact = predict(model, trained.weights, split)
        settings = Settings(max_bond=job.max_bond, cutoff=job.cutoff)
        rows = []
        for method in METHODS:
            results = certify_fixed(
                circuits, model.observable, settings, method, workers=context.workers
            )
            rows += [
                {
                    "circuit": f"{job.model.family.removeprefix('reupload-')}, "
                    f"{job.model.qubits} qubits, {job.model.depth} layers",
                    "method": method,
                    "input": index,
                    "half_width": result.half_width,
                    "error": abs(result.estimate - value),
                    "certified": result.certified,
                    "cpu_seconds": result.cpu_seconds,
                }
                for index, (result, value) in enumerate(zip(results, exact.tolist(), strict=True))
            ]
        return pl.DataFrame(rows)

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        summary: Summary = {
            "violations": metrics.filter(pl.col("error") > pl.col("half_width") + 1e-9).height
        }
        for (circuit,), group in metrics.group_by(["circuit"], maintain_order=True):
            widths = {
                method: group.filter(pl.col("method") == method)["half_width"].to_numpy()
                for method in METHODS
            }
            best_single = np.minimum(widths["state_only"], widths["operator_only"])
            summary[str(circuit)] = {
                "methods": {
                    method: {
                        "mean_half_width": round(float(widths[method].mean()), 4),
                        "certified": round(float(rows["certified"].to_numpy().mean()), 4),
                        "median_seconds": round(float(np.median(rows["cpu_seconds"])), 4),
                    }
                    for method in METHODS
                    if len(rows := group.filter(pl.col("method") == method))
                },
                "times_tighter_than_one_end": bootstrap(
                    best_single / widths["product"], lambda ratios: float(np.median(ratios))
                ),
            }
        return summary

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        circuits = metrics["circuit"].unique(maintain_order=True).to_list()
        figure, axes = panels(1, len(circuits), 4.8 * len(circuits), 3.4)
        for panel, circuit in zip(axes, circuits, strict=True):
            for position, (method, label) in enumerate(LABELS.items()):
                widths = metrics.filter(
                    (pl.col("circuit") == circuit) & (pl.col("method") == method)
                )["half_width"].to_numpy()
                color = SERIES[0 if method == "product" else 1]
                panel.scatter(widths, np.full(len(widths), position), s=18, color=color, alpha=0.4)
                panel.plot(np.median(widths), position, "|", color="#191919", ms=18, mew=2)
                panel.annotate(
                    label,
                    (0.0, position),
                    xycoords=("axes fraction", "data"),
                    xytext=(-8, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                )
            panel.set_xscale("log")
            panel.set_yticks([])
            panel.set_ylim(len(LABELS) - 0.5, -0.5)
            panel.set_title(circuit.capitalize())
            panel.set_xlabel("proven half-width per input, median marked")
        save(figure, metrics, directory, "e8_reference")
