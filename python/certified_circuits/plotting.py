from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure

INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2.0,
        "lines.markersize": 7,
        "legend.frameon": False,
        "legend.labelcolor": MUTED,
        "figure.constrained_layout.use": True,
        "savefig.dpi": 160,
        "svg.hashsalt": "certified_circuits",
    }
)


def panels(rows: int, columns: int, width: float, height: float) -> tuple[Figure, list[Axes]]:
    figure, axes = plt.subplots(rows, columns, figsize=(width, height), squeeze=False)
    return figure, list(axes.flat)


def reference(axes: Axes, value: float, label: str) -> None:
    axes.axhline(value, color=MUTED, linewidth=1.2, dashes=(5, 3), zorder=2)
    axes.annotate(
        label,
        (1.0, value),
        xycoords=("axes fraction", "data"),
        xytext=(-2, 4),
        textcoords="offset points",
        ha="right",
        color=MUTED,
        fontsize=8.5,
    )


def save(figure: Figure, data: pl.DataFrame, directory: Path, name: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{name}.png")
    figure.savefig(directory / f"{name}.svg", metadata={"Date": None})
    plt.close(figure)
    data.write_csv(directory / f"{name}.csv")
