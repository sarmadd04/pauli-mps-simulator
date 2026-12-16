from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from certified_circuits.experiments.base import Summary
from certified_circuits.experiments.e3_families import Families, per_model
from certified_circuits.plotting import SERIES, panels, save

CERTIFIED = 0.95
PLATEAU_MARGIN = 0.01


def plateau(depths: np.ndarray, accuracies: np.ndarray) -> int:
    best = accuracies.max()
    return int(depths[np.argmax(accuracies >= best - PLATEAU_MARGIN)])


def certified_until(depths: np.ndarray, fractions: np.ndarray) -> int | None:
    failed = np.flatnonzero(fractions < CERTIFIED)
    if len(failed) == 0:
        return int(depths[-1])
    return int(depths[failed[0] - 1]) if failed[0] > 0 else None


class UsefulDepth(Families):
    name = "E5"

    @property
    def collection(self) -> str:
        return "E3"

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        curves = _curves(metrics)
        rows = []
        for (family, task, qubits), group in sorted(curves.group_by(["family", "task", "qubits"])):
            ordered = group.sort("depth")
            depths = ordered["depth"].to_numpy()
            useful = plateau(depths, ordered["test_accuracy"].to_numpy())
            reach = certified_until(depths, ordered["certified_10s"].to_numpy())
            rows.append(
                {
                    "family": family,
                    "task": task,
                    "qubits": qubits,
                    "accuracy_plateaus_at": useful,
                    "certified_until": reach,
                    "deepest_tried": int(depths[-1]),
                    "supported": reach is not None and reach >= useful,
                }
            )
        margins = metrics.filter(pl.col("label").is_not_null())
        correlation = spearmanr(
            np.abs(margins["exact"].to_numpy()), margins["modeled_seconds"].to_numpy()
        )
        return {
            "shapes": rows,
            "supported": sum(bool(row["supported"]) for row in rows),
            "total": len(rows),
            "margin_cost_rank_correlation": round(float(correlation.statistic), 3),
        }

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        curves = _curves(metrics).filter(pl.col("family") != "qcnn")
        if not len(curves):
            return
        figure, axes = panels(1, 3, 11.5, 3.5)
        largest = curves.filter(pl.col("qubits") == pl.col("qubits").max())
        for slot, (key, group) in enumerate(largest.group_by(["family"], maintain_order=True)):
            line = (
                group.group_by("depth")
                .agg(pl.col("gradient_variance", "median_seconds").mean())
                .sort("depth")
            )
            label = str(key[0])
            axes[0].plot(
                line["depth"], line["median_seconds"], color=SERIES[slot], marker="o", label=label
            )
            axes[1].plot(
                line["depth"],
                line["gradient_variance"],
                color=SERIES[slot],
                marker="o",
                label=label,
            )
            points = metrics.filter(pl.col("family") == label).filter(pl.col("label").is_not_null())
            axes[2].scatter(
                points["exact"].abs(),
                points["modeled_seconds"],
                s=7,
                lw=0,
                color=SERIES[slot],
                alpha=0.35,
                label=label,
            )
        titles = ("Cost per input", "Gradient variance at the start", "Cost against margin")
        for panel, title in zip(axes, titles, strict=True):
            panel.set_yscale("log")
            panel.set_title(title)
            panel.set_xlabel("depth")
            panel.legend(fontsize=7)
        axes[0].set_ylabel("seconds")
        axes[2].set_xlabel("distance of the output from the threshold")
        save(figure, curves, directory, "e5_depth")


def _curves(metrics: pl.DataFrame) -> pl.DataFrame:
    return (
        per_model(metrics)
        .group_by(["family", "task", "qubits", "depth"], maintain_order=True)
        .agg(
            pl.col(
                "test_accuracy",
                "certified_1s",
                "certified_10s",
                "median_seconds",
                "gradient_variance",
            ).mean()
        )
    )
