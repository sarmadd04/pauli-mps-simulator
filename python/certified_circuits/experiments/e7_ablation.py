from __future__ import annotations

from pathlib import Path

import polars as pl

from certified_circuits.analysis.bootstrap import bootstrap
from certified_circuits.certify import Budget, cliques
from certified_circuits.experiments.base import Context, Experiment, Frozen, Summary
from certified_circuits.experiments.certification import certify_model
from certified_circuits.models.reupload import Topology
from certified_circuits.plotting import SERIES, panels, save
from certified_circuits.train import ModelSpec

FULL = "full method"


class AblationConfig(Frozen):
    topologies: tuple[Topology, ...] = ("ring", "varying")
    qubits: int = 12
    depths: tuple[int, ...] = (6, 10)
    pools: tuple[int, ...] = (1, 8, 128)
    seeds: int = 3
    inputs: int = 32
    seconds: tuple[float, ...] = (0.1, 1.0)
    steps: int = 250

    def budgets(self) -> dict[str, Budget]:
        return {
            FULL: Budget(),
            "absolute sum instead of cliques": Budget(norm_bound="absolute_sum"),
            "meeting layer fixed at the input": Budget(free_meeting=False),
            "no cross terms": Budget(cross_terms=False),
            "never moving up early": Budget(patience=1e9),
            **{f"clique pool of {pool}": Budget(norm_bound=cliques(pool)) for pool in self.pools},
        }


class AblationJob(Frozen):
    model: ModelSpec
    variant: str
    budget: Budget
    inputs: int


class Ablation(Experiment[AblationConfig, AblationJob]):
    name = "E7"
    config_type = AblationConfig

    def models(self, config: AblationConfig) -> list[ModelSpec]:
        return [
            ModelSpec.model_validate(
                {
                    "family": f"reupload-{topology}",
                    "task": "digits38",
                    "qubits": config.qubits,
                    "depth": depth,
                    "seed": seed,
                    "steps": config.steps,
                }
            )
            for seed in range(config.seeds)
            for topology in config.topologies
            for depth in config.depths
        ]

    def jobs(self, config: AblationConfig) -> list[AblationJob]:
        return [
            AblationJob(
                model=spec,
                variant=variant,
                budget=budget.model_copy(update={"seconds": seconds}),
                inputs=config.inputs,
            )
            for spec in self.models(config)
            for variant, budget in config.budgets().items()
            for seconds in config.seconds
        ]

    def execute(self, job: AblationJob, context: Context) -> pl.DataFrame:
        trained = context.library.get(job.model)
        split = job.model.dataset().test.take(job.inputs)
        return certify_model(trained, split, job.budget, context).with_columns(
            pl.lit(job.variant).alias("variant"),
            pl.lit(job.budget.seconds).alias("budget"),
            pl.lit(job.model.identity).alias("model"),
        )

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        fractions = _fractions(metrics)
        summary: Summary = {}
        for (budget,), group in sorted(fractions.group_by(["budget"])):
            full = group.filter(pl.col("variant") == FULL).select("model", full="certified")
            summary[f"{budget:g}s"] = {
                str(variant): {
                    "certified": round(float(rows["certified"].to_numpy().mean()), 4),
                    "change": bootstrap(
                        (joined := rows.join(full, on="model"))["certified"].to_numpy()
                        - joined["full"].to_numpy(),
                        lambda values: float(values.mean()),
                    ),
                }
                for (variant,), rows in group.group_by(["variant"], maintain_order=True)
            }
        return summary

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        fractions = _fractions(metrics)
        variants = fractions["variant"].unique(maintain_order=True).to_list()
        budgets = sorted(fractions["budget"].unique())
        figure, axes = panels(1, len(budgets), 4.6 * len(budgets), 3.6)
        for panel, budget in zip(axes, budgets, strict=True):
            for position, variant in enumerate(variants):
                group = fractions.filter(
                    (pl.col("variant") == variant) & (pl.col("budget") == budget)
                )
                mean = float(group["certified"].to_numpy().mean())
                panel.barh(position, mean, height=0.6, color=SERIES[0 if variant == FULL else 1])
                panel.scatter(
                    group["certified"],
                    [position] * len(group),
                    s=12,
                    color="#191919",
                    alpha=0.5,
                    zorder=3,
                )
            panel.set_yticks(range(len(variants)), variants)
            panel.invert_yaxis()
            panel.set_xlim(0.0, 1.03)
            panel.set_title(f"{budget:g} seconds per input")
            panel.set_xlabel("certified fraction")
        for panel in axes[1:]:
            panel.set_yticklabels([])
        save(figure, fractions, directory, "e7_ablation")


def _fractions(metrics: pl.DataFrame) -> pl.DataFrame:
    return metrics.group_by(["variant", "budget", "model"], maintain_order=True).agg(
        pl.col("label").is_not_null().mean().alias("certified"),
        pl.col("half_width").median().alias("median_half_width"),
    )
