from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from certified_circuits.analysis.bootstrap import bootstrap
from certified_circuits.baselines import FourierSurrogate, classical_accuracies
from certified_circuits.certify import Budget
from certified_circuits.data.registry import TaskName
from certified_circuits.experiments.base import Context, Experiment, Frozen, Summary
from certified_circuits.experiments.certification import agreement, certify_model
from certified_circuits.models.registry import FamilyName
from certified_circuits.plotting import MUTED, SERIES, panels, save
from certified_circuits.train import ModelSpec, predict

BUDGETS = (1.0, 10.0)
KEYS = ["family", "task", "qubits", "depth", "seed"]


class FamiliesConfig(Frozen):
    families: tuple[FamilyName, ...] = ("reupload-ring", "reupload-varying", "zz-map")
    tasks: tuple[TaskName, ...] = ("digits38", "manifold")
    qubits: tuple[int, ...] = (8, 10, 12)
    depths: tuple[int, ...] = (2, 4, 6, 8, 10)
    convolutional_qubits: tuple[int, ...] = (8, 16)
    convolutional_stages: tuple[int, ...] = (1, 2, 3)
    seeds: int = 3
    inputs: int = 32
    steps: int = 250
    seconds: float = max(BUDGETS)


class FamiliesJob(Frozen):
    model: ModelSpec
    inputs: int
    seconds: float


class Families(Experiment[FamiliesConfig, FamiliesJob]):
    name = "E3"
    config_type = FamiliesConfig

    def models(self, config: FamiliesConfig) -> list[ModelSpec]:
        variational = [
            ModelSpec(
                family=family, task=task, qubits=qubits, depth=depth, seed=seed, steps=config.steps
            )
            for seed in range(config.seeds)
            for qubits in config.qubits
            for family in config.families
            for task in config.tasks
            for depth in config.depths
        ]
        convolutional = [
            ModelSpec(
                family="qcnn",
                task="cluster",
                qubits=qubits,
                depth=stages,
                seed=seed,
                steps=config.steps,
            )
            for seed in range(config.seeds)
            for qubits in config.convolutional_qubits
            for stages in config.convolutional_stages
        ]
        return convolutional + variational

    def jobs(self, config: FamiliesConfig) -> list[FamiliesJob]:
        return [
            FamiliesJob(model=spec, inputs=config.inputs, seconds=config.seconds)
            for spec in self.models(config)
        ]

    def execute(self, job: FamiliesJob, context: Context) -> pl.DataFrame:
        spec = job.model
        trained = context.library.get(spec)
        data = spec.dataset(context.store.cache)
        metrics = certify_model(
            trained, data.test.take(job.inputs), Budget(seconds=job.seconds), context
        )
        extra: dict[str, float | None] = {"surrogate_accuracy": None, "surrogate_agreement": None}
        if spec.task != "cluster":
            model = spec.build()
            outputs = predict(model, trained.weights, data.train)
            surrogate = FourierSurrogate(data.train.features.shape[1]).fit(
                data.train.features, outputs
            )
            imitation = surrogate.predict(data.test.features)
            extra = {
                "surrogate_accuracy": agreement(data.test.labels.astype(float), imitation),
                "surrogate_agreement": agreement(
                    predict(model, trained.weights, data.test), imitation
                ),
            }
        columns: dict[str, object] = {
            **spec.model_dump(include=set(KEYS)),
            "test_accuracy": trained.test_accuracy,
            "train_accuracy": trained.train_accuracy,
            "gradient_variance": trained.initial_gradient_variance,
            **extra,
            **{
                name.replace(" ", "_"): accuracy
                for name, accuracy in classical_accuracies(data).items()
            },
        }
        return metrics.with_columns(
            pl.lit(value, pl.Float64 if value is None else None).alias(name)
            for name, value in columns.items()
        )

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        models = per_model(metrics)
        summary: Summary = {
            "models": len(models),
            "inputs": len(metrics),
            "violations": int(metrics["violated"].sum()),
            "families": {},
        }
        for (family,), group in sorted(models.group_by(["family"])):
            summary["families"][str(family)] = {
                "certified_1s": bootstrap(group["certified_1s"].to_numpy(), _mean),
                "certified_10s": bootstrap(group["certified_10s"].to_numpy(), _mean),
                "test_accuracy": bootstrap(group["test_accuracy"].to_numpy(), _mean),
                "deepest": self._deepest(group),
            }
        surrogates = models.drop_nulls("surrogate_agreement")
        if len(surrogates):
            summary["surrogate_agreement"] = bootstrap(
                surrogates["surrogate_agreement"].to_numpy(), _mean
            )
        summary["baselines"] = [
            {name: _round(value) for name, value in row.items()}
            for row in models.group_by(["task", "qubits"])
            .agg(
                pl.col("test_accuracy").max().alias("best_quantum"),
                pl.col("logistic_regression").first(),
                pl.col("support_vector_machine").first(),
                pl.col("random_forest").first(),
            )
            .sort("task", "qubits")
            .iter_rows(named=True)
        ]
        return summary

    @staticmethod
    def _deepest(group: pl.DataFrame) -> Summary:
        depth, qubits = max(group["depth"].to_list()), max(group["qubits"].to_list())
        hardest = group.filter((pl.col("depth") == depth) & (pl.col("qubits") == qubits))
        return {
            "qubits": qubits,
            "depth": depth,
            "certified_1s": _round(_mean(hardest["certified_1s"].to_numpy())),
            "certified_10s": _round(_mean(hardest["certified_10s"].to_numpy())),
            "models": len(hardest),
        }

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        models = per_model(metrics)
        trained = models.filter(pl.col("family") != "qcnn")
        trained = trained if len(trained) else models
        size = max(trained["qubits"].to_list())
        largest = trained.filter(pl.col("qubits") == size)
        tasks = largest["task"].unique(maintain_order=True).to_list()
        families = largest["family"].unique(maintain_order=True).to_list()
        figure, axes = panels(2, len(tasks), 4.4 * len(tasks), 6.4)
        for column, task in enumerate(tasks):
            accuracy, cost = axes[column], axes[column + len(tasks)]
            here = largest.filter(pl.col("task") == task)
            for slot, family in enumerate(families):
                group = here.filter(pl.col("family") == family)
                style = {"color": SERIES[slot], "marker": "o", "markersize": 6, "label": family}
                for panel, field in ((accuracy, "test_accuracy"), (cost, "slowest_seconds")):
                    line = group.group_by("depth").agg(pl.col(field).mean()).sort("depth")
                    panel.plot(line["depth"], line[field], **style)
            baseline = here["support_vector_machine"].to_numpy().mean()
            accuracy.axhline(baseline, color=MUTED, linewidth=1.2, label="support vector machine")
            accuracy.set_ylim(0.4, 1.02)
            accuracy.set_title(f"{task}, {size} qubits")
            cost.set_yscale("log")
            cost.set_xlabel("depth")
            for panel in (accuracy, cost):
                panel.set_xticks(sorted(here["depth"].unique()))
        axes[0].set_ylabel("test accuracy")
        axes[len(tasks)].set_ylabel("seconds to certify 95% of inputs")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside lower center", ncols=3)
        save(figure, models, directory, "e3_families")


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values))


def _round(value: object) -> object:
    return round(value, 4) if isinstance(value, float) else value


def per_model(metrics: pl.DataFrame) -> pl.DataFrame:
    decided = pl.col("label").is_not_null()
    within = [
        (decided & (pl.col("modeled_seconds") <= budget)).mean().alias(f"certified_{budget:.0f}s")
        for budget in BUDGETS
    ]
    details = (
        "test_accuracy",
        "train_accuracy",
        "gradient_variance",
        "surrogate_accuracy",
        "surrogate_agreement",
        "logistic_regression",
        "support_vector_machine",
        "random_forest",
    )
    needed = pl.when(decided).then(pl.col("modeled_seconds")).otherwise(float("inf"))
    return (
        metrics.group_by(KEYS, maintain_order=True)
        .agg(
            *within,
            needed.quantile(0.95, "higher").alias("slowest_seconds"),
            pl.col("modeled_seconds").median().alias("median_seconds"),
            pl.col("cpu_seconds").median().alias("median_cpu_seconds"),
            *(pl.col(name).first() for name in details),
        )
        .sort(KEYS)
    )
