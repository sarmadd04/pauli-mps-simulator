from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from certified_circuits.analysis.growth import bootstrap_growth
from certified_circuits.certify import Budget, certify_batch, half_width
from certified_circuits.experiments.base import Context, Experiment, Frozen, Summary
from certified_circuits.models.reupload import Topology
from certified_circuits.plotting import SERIES, panels, save
from certified_circuits.train import ModelSpec

Weights = Literal["trained", "random"]
Goal = Literal["label", "half_width"]
COVERAGE = 0.95
TARGET = 0.1


class ScalingConfig(Frozen):
    topologies: tuple[Topology, ...] = ("ring", "varying")
    qubits: tuple[int, ...] = (6, 8, 10, 12, 14)
    seeds: int = 3
    inputs: int = 16
    seconds: float = 30.0
    steps: int = 250


class ScalingJob(Frozen):
    model: ModelSpec
    weights: Weights
    goal: Goal
    inputs: int
    seconds: float


class Scaling(Experiment[ScalingConfig, ScalingJob]):
    name = "E4"
    config_type = ScalingConfig

    def models(self, config: ScalingConfig) -> list[ModelSpec]:
        return [
            ModelSpec.model_validate(
                {
                    "family": f"reupload-{topology}",
                    "task": "digits38",
                    "qubits": qubits,
                    "depth": qubits,
                    "seed": seed,
                    "steps": config.steps,
                }
            )
            for qubits in sorted(config.qubits, reverse=True)
            for seed in range(config.seeds)
            for topology in config.topologies
        ]

    def jobs(self, config: ScalingConfig) -> list[ScalingJob]:
        weights: tuple[Weights, ...] = ("trained", "random")
        goals: tuple[Goal, ...] = ("label", "half_width")
        return [
            ScalingJob(
                model=spec, weights=kind, goal=goal, inputs=config.inputs, seconds=config.seconds
            )
            for spec in reversed(self.models(config))
            for kind in weights
            for goal in goals
        ]

    def execute(self, job: ScalingJob, context: Context) -> pl.DataFrame:
        spec = job.model
        model = spec.build()
        features = spec.dataset().test.take(job.inputs).features
        if job.weights == "trained":
            parameters = context.library.get(spec).weights
        else:
            parameters = model.random_parameters(np.random.default_rng(spec.seed))
        budget = Budget(
            seconds=job.seconds,
            goal="label" if job.goal == "label" else half_width(TARGET),
        )
        results = certify_batch(
            [model.circuit.bind(parameters, row) for row in features],
            model.observable,
            budget=budget,
            workers=context.workers,
        )
        return pl.DataFrame(
            [
                {
                    "topology": spec.family.removeprefix("reupload-"),
                    "qubits": spec.qubits,
                    "seed": spec.seed,
                    "weights": job.weights,
                    "goal": job.goal,
                    "input": index,
                    "reached": (
                        result.certified if job.goal == "label" else result.half_width <= TARGET
                    ),
                    "half_width": result.half_width,
                    "modeled_seconds": result.modeled_seconds,
                    "cpu_seconds": result.cpu_seconds,
                    "limit": job.seconds,
                    **result.cost,
                }
                for index, result in enumerate(results)
            ]
        )

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        costs = required_costs(metrics)
        summary: Summary = {"fits": []}
        keys = ["topology", "goal", "weights"]
        for (topology, goal, weights), group in sorted(costs.group_by(keys)):
            sizes = {
                int(size[0]): rows["cost"].to_numpy()
                for size, rows in sorted(group.group_by(["qubits"]))
                if not rows["censored"].any()
            }
            summary["fits"].append(
                {
                    "topology": topology,
                    "goal": goal,
                    "weights": weights,
                    "median_cost": {
                        str(n): round(float(np.median(c)), 4) for n, c in sizes.items()
                    },
                    "censored_sizes": sorted(
                        set(group.filter(pl.col("censored"))["qubits"].to_list())
                    ),
                    "growth": bootstrap_growth(sizes) if len(sizes) >= 4 else None,
                }
            )
        return summary

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        costs = required_costs(metrics)
        topologies = costs["topology"].unique(maintain_order=True).to_list()
        cells = [(topology, goal) for topology in topologies for goal in ("label", "half_width")]
        figure, axes = panels(len(topologies), 2, 8.4, 3.2 * len(topologies))
        titles = {"label": "certify 95% of labels", "half_width": "reach a half-width of 0.1"}
        for panel, (topology, goal) in zip(axes, cells, strict=True):
            for slot, weights in enumerate(("trained", "random")):
                group = costs.filter(
                    (pl.col("topology") == topology)
                    & (pl.col("goal") == goal)
                    & (pl.col("weights") == weights)
                )
                line = group.group_by("qubits").agg(pl.col("cost").median()).sort("qubits")
                panel.plot(line["qubits"], line["cost"], color=SERIES[slot], label=weights)
                for censored, marker in ((False, "o"), (True, "^")):
                    points = group.filter(pl.col("censored") == censored)
                    panel.scatter(
                        points["qubits"],
                        points["cost"],
                        color=SERIES[slot],
                        marker=marker,
                        s=34,
                        edgecolors="white",
                        zorder=3,
                        label="stopped at the budget" if censored and slot == 0 else None,
                    )
            panel.set_yscale("log")
            panel.set_xticks(sorted(costs["qubits"].unique()))
            panel.set_title(f"{topology}: {titles[goal]}")
            panel.set_xlabel("qubits = depth")
            panel.set_ylabel("seconds per input")
            panel.legend(fontsize=8)
        save(figure, costs, directory, "e4_scaling")


def required_costs(metrics: pl.DataFrame) -> pl.DataFrame:
    cost = pl.when(pl.col("reached")).then(pl.col("modeled_seconds")).otherwise(float("inf"))
    return (
        metrics.with_columns(cost.alias("needed"))
        .group_by(["topology", "qubits", "goal", "weights", "seed"], maintain_order=True)
        .agg(
            pl.col("needed").quantile(COVERAGE, "higher").alias("needed"),
            pl.col("limit").first(),
            pl.col("reached").mean().alias("reached"),
        )
        .with_columns(
            pl.col("needed").is_infinite().alias("censored"),
            pl.min_horizontal("needed", "limit").alias("cost"),
        )
        .drop("needed")
        .sort("topology", "goal", "weights", "qubits", "seed")
    )
