from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from certified_circuits.analysis.bootstrap import bootstrap
from certified_circuits.certify import METHODS, MethodName, Settings, certify_fixed
from certified_circuits.circuits import BoundCircuit, ObservableTerms
from certified_circuits.experiments.base import Context, Experiment, Frozen, Summary
from certified_circuits.models.controls import resampled
from certified_circuits.models.reupload import Topology
from certified_circuits.oracle import exact_value
from certified_circuits.plotting import SERIES, panels, reference, save
from certified_circuits.train import ModelSpec

Variant = MethodName | Literal["absolute_sum"]
VARIANTS: tuple[Variant, ...] = (*METHODS, "absolute_sum")
LADDER = ((4, 1e-2), (8, 3e-3), (16, 1e-3), (32, 3e-4), (64, 1e-4), (128, 3e-5))
TARGET = 0.1
TRAINED_QUBITS = 12


class MethodsConfig(Frozen):
    topologies: tuple[Topology, ...] = ("ring", "varying")
    depths: tuple[int, ...] = (6, 10)
    qubits: tuple[int, ...] = (12, 16, 20, 24)
    circuits: int = 6
    levels: int = 4
    state_levels: int = 6
    trained_qubits: int = TRAINED_QUBITS
    steps: int = 250
    max_terms: int = 500_000


class MethodsJob(Frozen):
    topology: Topology
    depth: int
    qubits: int
    circuit: int
    levels: int
    state_levels: int
    trained_qubits: int
    steps: int
    max_terms: int

    @property
    def source(self) -> ModelSpec:
        return ModelSpec.model_validate(
            {
                "family": f"reupload-{self.topology}",
                "task": "digits38",
                "qubits": self.trained_qubits,
                "depth": self.depth,
                "steps": self.steps,
            }
        )


def _subject(job: MethodsJob, context: Context) -> tuple[BoundCircuit, ObservableTerms]:
    source = job.source
    trained = context.library.get(source)
    features = source.dataset().test.features
    if job.qubits == job.trained_qubits:
        model = source.build()
        return model.circuit.bind(trained.weights, features[job.circuit]), model.observable
    control = resampled(
        trained.weights,
        features,
        source.qubits,
        source.depth,
        job.topology,
        job.qubits,
        job.depth,
        count=1,
        seed=job.circuit,
    )
    circuit = control.model.circuit.bind(control.parameters, control.features[0])
    return circuit, control.model.observable


def _cheapest(group: pl.DataFrame, target: float) -> float:
    reached = group.filter(pl.col("half_width") <= target)["cpu_seconds"].to_numpy()
    return float(reached.min()) if len(reached) else float("inf")


class Methods(Experiment[MethodsConfig, MethodsJob]):
    name = "E2"
    config_type = MethodsConfig

    def models(self, config: MethodsConfig) -> list[ModelSpec]:
        return list(dict.fromkeys(job.source for job in self.jobs(config)))

    def jobs(self, config: MethodsConfig) -> list[MethodsJob]:
        shared = {"levels", "state_levels", "trained_qubits", "steps", "max_terms"}
        return [
            MethodsJob(
                topology=topology,
                depth=depth,
                qubits=qubits,
                circuit=circuit,
                **config.model_dump(include=shared),
            )
            for qubits in config.qubits
            for depth in config.depths
            for topology in config.topologies
            for circuit in range(config.circuits)
        ]

    def execute(self, job: MethodsJob, context: Context) -> pl.DataFrame:
        circuit, observable = _subject(job, context)
        exact = exact_value(circuit, observable)
        rows = []
        for variant in VARIANTS:
            absolute = variant == "absolute_sum"
            method: MethodName = "product" if variant == "absolute_sum" else variant
            levels = job.state_levels if variant == "state_only" else job.levels
            for level, (bond, cutoff) in enumerate(LADDER[:levels]):
                settings = Settings(max_bond=bond, cutoff=cutoff, max_terms=job.max_terms)
                if absolute:
                    settings = settings.model_copy(update={"norm_bound": "absolute_sum"})
                result = certify_fixed([circuit], observable, settings, method, workers=1)[0]
                rows.append(
                    {
                        "topology": job.topology,
                        "depth": job.depth,
                        "qubits": job.qubits,
                        "circuit": job.circuit,
                        "variant": variant,
                        "level": level,
                        "half_width": result.half_width,
                        "error": abs(result.estimate - exact),
                        "cpu_seconds": result.cpu_seconds,
                        "modeled_seconds": result.modeled_seconds,
                        **result.cost,
                    }
                )
        return pl.DataFrame(rows)

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        keys = ["topology", "depth", "qubits"]
        summary: Summary = {"shapes": [], "hypothesis_1": {}}
        for (topology, depth, qubits), shape in sorted(metrics.group_by(keys)):
            row: Summary = {"topology": topology, "depth": depth, "qubits": qubits}
            for variant in VARIANTS:
                group = shape.filter(pl.col("variant") == variant)
                costs = [_cheapest(c, TARGET) for _, c in group.group_by("circuit")]
                tightest = (
                    group.sort("half_width")
                    .group_by("circuit")
                    .agg(pl.col("half_width", "cpu_seconds").first())
                )
                row[variant] = {
                    "reached": int(np.isfinite(costs).sum()),
                    "of": len(costs),
                    "median_seconds": _finite(float(np.median(costs))),
                    "tightest_median": round(
                        float(np.median(tightest["half_width"].to_numpy())), 4
                    ),
                    "tightest_seconds": round(
                        float(np.median(tightest["cpu_seconds"].to_numpy())), 2
                    ),
                }
            summary["shapes"].append(row)
        summary["hypothesis_1"] = self._first_hypothesis(metrics)
        informative = metrics.filter(
            (pl.col("variant") == "product") & (pl.col("error") > 1e-12)
        ).with_columns((pl.col("half_width") / pl.col("error")).alias("slack"))
        summary["median_slack"] = round(float(np.median(informative["slack"].to_numpy())), 1)
        return summary

    @staticmethod
    def _first_hypothesis(metrics: pl.DataFrame) -> Summary:
        large = metrics.filter((pl.col("topology") == "varying") & (pl.col("qubits") >= 20))
        speedups, product_only, neither = [], 0, 0
        for _, group in large.group_by(["depth", "qubits", "circuit"]):
            product, state = (
                _cheapest(group.filter(pl.col("variant") == variant), TARGET)
                for variant in ("product", "state_only")
            )
            if np.isfinite(product) and np.isfinite(state):
                speedups.append(state / product)
            elif np.isfinite(product):
                product_only += 1
            elif np.isinf(state):
                neither += 1
        return {
            "both_reached": len(speedups),
            "product_only": product_only,
            "neither": neither,
            "speedup": bootstrap(np.array(speedups)) if speedups else None,
        }

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        sizes = sorted(metrics["qubits"].unique())
        shapes = [
            (topology, depth)
            for topology in metrics["topology"].unique(maintain_order=True)
            for depth in sorted(metrics["depth"].unique())
        ]
        figure, axes = panels(len(shapes), len(sizes), 3.1 * len(sizes), 2.7 * len(shapes))
        cells = [(shape, size) for shape in shapes for size in sizes]
        for panel, ((topology, depth), size) in zip(axes, cells, strict=True):
            shape = metrics.filter(
                (pl.col("topology") == topology)
                & (pl.col("depth") == depth)
                & (pl.col("qubits") == size)
            )
            for slot, variant in enumerate(VARIANTS):
                line = (
                    shape.filter(pl.col("variant") == variant)
                    .group_by("level")
                    .agg(pl.col("cpu_seconds").median(), pl.col("half_width").median())
                    .sort("level")
                )
                panel.plot(
                    line["cpu_seconds"],
                    line["half_width"],
                    color=SERIES[slot],
                    marker="o",
                    markersize=4,
                    label=variant.replace("_", " "),
                )
            reference(panel, TARGET, "")
            panel.set_xscale("log")
            panel.set_yscale("log")
            panel.set_title(f"{topology}, depth {depth}, {size} qubits", fontsize=9)
        for panel in axes[-len(sizes) :]:
            panel.set_xlabel("CPU seconds")
        for panel in axes[:: len(sizes)]:
            panel.set_ylabel("half-width")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside lower center", ncols=len(VARIANTS))
        save(figure, metrics, directory, "e2_methods")


def _finite(value: float) -> float | None:
    return round(value, 3) if np.isfinite(value) else None
