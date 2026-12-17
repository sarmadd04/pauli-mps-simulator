from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from sklearn.svm import SVC

from certified_circuits.circuits import ComplexArray
from certified_circuits.data.base import Split
from certified_circuits.data.registry import TaskName, load_task
from certified_circuits.experiments.base import Context, Experiment, Frozen, Summary
from certified_circuits.models.zz_map import zz_map
from certified_circuits.oracle import exact_state
from certified_circuits.plotting import SERIES, panels, save

STRENGTHS = (0.1, 1.0, 10.0, 100.0)
FOLDS = 5


class BandwidthConfig(Frozen):
    tasks: tuple[TaskName, ...] = ("digits38", "manifold")
    qubits: tuple[int, ...] = (8, 10, 12)
    bandwidths: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125)


class BandwidthJob(Frozen):
    task: TaskName
    qubits: int
    bandwidth: float


def encoded_states(split: Split, qubits: int, bandwidth: float) -> ComplexArray:
    model = zz_map(qubits, 0, bandwidth)
    nothing = np.zeros(model.circuit.parameter_count)
    rows = model.prepare(split.features)
    return np.stack([exact_state(model.circuit.bind(nothing, row)) for row in rows])


class Bandwidth(Experiment[BandwidthConfig, BandwidthJob]):
    name = "E9"
    config_type = BandwidthConfig

    def jobs(self, config: BandwidthConfig) -> list[BandwidthJob]:
        return [
            BandwidthJob(task=task, qubits=qubits, bandwidth=bandwidth)
            for task in config.tasks
            for qubits in config.qubits
            for bandwidth in config.bandwidths
        ]

    def execute(self, job: BandwidthJob, context: Context) -> pl.DataFrame:
        data = load_task(job.task, job.qubits, context.store.cache)
        train = encoded_states(data.train, job.qubits, job.bandwidth)
        test = encoded_states(data.test, job.qubits, job.bandwidth)
        kernel = np.abs(train.conj() @ train.T) ** 2
        labels = data.train.labels
        fold = np.random.default_rng(0).permutation(len(labels)) % FOLDS

        def validation(strength: float) -> float:
            scores = []
            for held in range(FOLDS):
                seen, unseen = np.flatnonzero(fold != held), np.flatnonzero(fold == held)
                machine = SVC(C=strength, kernel="precomputed")
                machine.fit(kernel[np.ix_(seen, seen)], labels[seen])
                scores.append(machine.score(kernel[np.ix_(unseen, seen)], labels[unseen]))
            return float(np.mean(scores))

        best = max(STRENGTHS, key=validation)
        machine = SVC(C=best, kernel="precomputed").fit(kernel, labels)
        others = kernel[~np.eye(len(kernel), dtype=bool)]
        return pl.DataFrame(
            {
                **job.model_dump(),
                "overlap": float(others.mean()),
                "accuracy": float(
                    machine.score(np.abs(test.conj() @ train.T) ** 2, data.test.labels)
                ),
            }
        )

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        summary: Summary = {}
        for (bandwidth,), group in sorted(metrics.group_by(["bandwidth"])):
            accuracy = group["accuracy"].to_numpy()
            summary[f"{bandwidth:g}"] = {
                "lowest_accuracy": round(float(accuracy.min()), 4),
                "highest_accuracy": round(float(accuracy.max()), 4),
                "mean_accuracy": round(float(accuracy.mean()), 4),
                "mean_overlap": round(float(group["overlap"].to_numpy().mean()), 4),
            }
        return summary

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        tasks = metrics["task"].unique(maintain_order=True).to_list()
        figure, axes = panels(2, len(tasks), 4.4 * len(tasks), 5.6)
        for column, task in enumerate(tasks):
            here = metrics.filter(pl.col("task") == task)
            for slot, qubits in enumerate(sorted(here["qubits"].unique())):
                line = here.filter(pl.col("qubits") == qubits).sort("bandwidth")
                for row, field in enumerate(("accuracy", "overlap")):
                    axes[row * len(tasks) + column].plot(
                        line["bandwidth"],
                        line[field],
                        color=SERIES[slot],
                        marker="o",
                        label=f"{qubits} qubits",
                    )
            for row in range(2):
                panel = axes[row * len(tasks) + column]
                panel.set_xscale("log", base=2)
                ticks = sorted(here["bandwidth"].unique())
                panel.set_xticks(ticks, [f"{value:g}" for value in ticks])
            axes[column].set_title(task)
            axes[column].set_ylim(0.4, 1.02)
            axes[len(tasks) + column].set_xlabel("angle scale")
        axes[0].set_ylabel("exact kernel, test accuracy")
        axes[len(tasks)].set_ylabel("mean overlap of two inputs")
        axes[0].legend(fontsize=8)
        save(figure, metrics, directory, "e9_bandwidth")
