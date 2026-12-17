from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from certified_circuits.certify import METHODS
from certified_circuits.experiments.base import Context, Experiment, Frozen, Summary
from certified_circuits.plotting import MUTED, SERIES, panels, save
from certified_circuits.random_instances import random_instance


class SoundnessConfig(Frozen):
    instances: int = 20_000
    chunk: int = 1000


class Chunk(Frozen):
    first: int
    count: int


def _check(seed: int) -> dict[str, object]:
    instance = random_instance(seed)
    result, exact = instance.solve(), instance.exact()
    return {
        "seed": seed,
        "qubits": instance.circuit.qubits,
        "depth": instance.circuit.circuit.depth,
        "method": instance.method,
        "half_width": result.half_width,
        "error": abs(result.estimate - exact),
        "violated": abs(result.estimate - exact) > result.half_width,
        "wrong_label": result.label is not None and result.label * exact < 0,
    }


class Soundness(Experiment[SoundnessConfig, Chunk]):
    name = "E1"
    config_type = SoundnessConfig

    def jobs(self, config: SoundnessConfig) -> list[Chunk]:
        return [
            Chunk(first=first, count=min(config.chunk, config.instances - first))
            for first in range(0, config.instances, config.chunk)
        ]

    def execute(self, job: Chunk, context: Context) -> pl.DataFrame:
        seeds = range(job.first, job.first + job.count)
        with ThreadPoolExecutor(context.workers) as pool:
            return pl.DataFrame(list(pool.map(_check, seeds)))

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        allowance = 1e-8
        informative = metrics.filter(pl.col("half_width") > 1e-6)
        return {
            "instances": len(metrics),
            "violations": int(metrics["violated"].sum()),
            "wrong_labels": int(metrics["wrong_label"].sum()),
            "largest_rounding": float(
                np.max((metrics["error"] - metrics["half_width"] + allowance).to_numpy())
            ),
            "closest_call": round(
                float(np.max((informative["error"] / informative["half_width"]).to_numpy())), 4
            ),
        }

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        figure, axes = panels(1, 4, 11.5, 3.2)
        for slot, (panel, method) in enumerate(zip(axes, METHODS, strict=True)):
            group = metrics.filter(pl.col("method") == method)
            widths = np.maximum(group["half_width"].to_numpy(), 1e-9)
            errors = np.maximum(group["error"].to_numpy(), 1e-17)
            panel.scatter(widths, errors, s=5, color=SERIES[slot], alpha=0.35, lw=0)
            panel.plot([1e-9, 1e2], [1e-9, 1e2], color=MUTED, linewidth=1.2)
            panel.set_xscale("log")
            panel.set_yscale("log")
            panel.set_title(method.replace("_", " ").capitalize())
            panel.set_xlabel("certified half-width")
        axes[0].set_ylabel("true error")
        save(figure, metrics, directory, "e1_soundness")
