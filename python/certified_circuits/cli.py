from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

from certified_circuits.certify import (
    METHODS,
    Budget,
    Result,
    Settings,
    certify_batch,
    certify_fixed,
    default_workers,
    verify,
)
from certified_circuits.data.registry import TaskName
from certified_circuits.experiments.base import Context
from certified_circuits.experiments.registry import EXPERIMENTS
from certified_circuits.experiments.sweep import (
    available_experiments,
    load_config,
    publish,
    run_experiment,
    stored_metrics,
)
from certified_circuits.models.registry import FamilyName
from certified_circuits.random_instances import random_instance
from certified_circuits.report import refresh_readme
from certified_circuits.store import ResultStore
from certified_circuits.train import ModelLibrary, ModelSpec

app = typer.Typer(no_args_is_help=True, add_completion=False)

ResultsOption = Annotated[Path, typer.Option(help="Directory that holds every run.")]
ConfigsOption = Annotated[Path, typer.Option(help="Directory of experiment profiles.")]
ModelsOption = Annotated[Path, typer.Option(help="Directory of trained models.")]
ProfileOption = Annotated[str, typer.Option(help="smoke, laptop or extended.")]
WorkersOption = Annotated[int, typer.Option(min=1, help="Inputs certified at once.")]
SELFCHECK_INSTANCES = 200


def _print_certificate(result: Result) -> None:
    low, high = result.interval
    label = "undecided" if result.label is None else f"{result.label:+d}"
    typer.echo(f"interval       [{low:+.6f}, {high:+.6f}]")
    typer.echo(f"label          {label}")
    typer.echo(f"half-width     {result.half_width:.3e}")
    typer.echo(f"meeting layer  {result.meeting_layer}")
    for source, share in (result.breakdown or {}).items():
        typer.echo(f"  from {source:<12} {share:.3e}")
    typer.echo(f"cpu seconds    {result.cpu_seconds:.3f}")


@app.command(help="Certify one test input of a trained model, or check a saved certificate.")
def certify(
    model: Annotated[str | None, typer.Option(help="Name of a model in the models folder.")] = None,
    input_index: Annotated[int, typer.Option("--input", help="Index of the test input.")] = 0,
    method: Annotated[str, typer.Option(help="auto, or one of the four methods.")] = "auto",
    bond: Annotated[int, typer.Option(help="Bond dimension when the method is forced.")] = 32,
    cutoff: Annotated[float, typer.Option(help="Term cutoff when the method is forced.")] = 3e-4,
    seconds: Annotated[float, typer.Option(help="Budget per input.")] = 60.0,
    output: Annotated[Path | None, typer.Option(help="Save the certificate as JSON.")] = None,
    check: Annotated[Path | None, typer.Option(help="Re-verify a saved certificate.")] = None,
    models: ModelsOption = Path("artifacts/models"),
    results: ResultsOption = Path("results"),
) -> None:
    if check is not None:
        verify(json.loads(check.read_text()))
        typer.echo("the stored ledger reproduces this certificate")
        return
    if model is None:
        raise typer.BadParameter("give --model or --check")
    trained = ModelLibrary(models).load(model)
    quantum = trained.spec.build()
    split = trained.spec.dataset(results / "cache").test
    if not 0 <= input_index < len(split):
        raise typer.BadParameter(f"the test split has {len(split)} inputs")
    features = quantum.prepare(split.features[input_index])
    circuits = [quantum.circuit.bind(trained.weights, features)]
    states = None if split.states is None else [split.states[input_index]]
    if method == "auto":
        budget = Budget(seconds=seconds)
        result = certify_batch(
            circuits, quantum.observable, budget=budget, initial_states=states, workers=1
        )[0]
    else:
        chosen = next((known for known in METHODS if known == method), None)
        if chosen is None:
            raise typer.BadParameter(f"choose auto, {', '.join(METHODS)}")
        settings = Settings(max_bond=bond, cutoff=cutoff)
        result = certify_fixed(
            circuits, quantum.observable, settings, chosen, initial_states=states, workers=1
        )[0]
    _print_certificate(result)
    if output is not None and result.certificate is not None:
        output.write_text(json.dumps(result.certificate, indent=2) + "\n")
        typer.echo(f"wrote {output}")


@app.command(help="Train one model and store its parameters.")
def train(
    family: FamilyName = "reupload-ring",
    task: TaskName = "digits38",
    qubits: int = 12,
    depth: int = 6,
    seed: int = 0,
    steps: int = 250,
    models: ModelsOption = Path("artifacts/models"),
    results: ResultsOption = Path("results"),
) -> None:
    spec = ModelSpec(family=family, task=task, qubits=qubits, depth=depth, seed=seed, steps=steps)
    trained = ModelLibrary(models, results / "cache").get(spec)
    typer.echo(f"model           {spec.identity}")
    typer.echo(f"train accuracy  {trained.train_accuracy:.4f}")
    typer.echo(f"test accuracy   {trained.test_accuracy:.4f}")


@app.command(help="Run experiments, skipping everything that already finished.")
def sweep(
    experiment: Annotated[list[str] | None, typer.Option(help="Repeat to run several.")] = None,
    profile: ProfileOption = "laptop",
    workers: WorkersOption = default_workers(),
    models: ModelsOption = Path("artifacts/models"),
    results: ResultsOption = Path("results"),
    configs: ConfigsOption = Path("configs"),
) -> None:
    store = ResultStore(results)
    context = Context(store, ModelLibrary(models, store.cache), workers)
    for name in experiment or available_experiments(profile, configs):
        selected = EXPERIMENTS[name.upper()]
        typer.echo(f"{selected.name}: started")
        metrics = run_experiment(
            selected, load_config(selected, profile, configs), context, typer.echo
        )
        publish(selected, metrics, profile, store)
        typer.echo(f"{selected.name}: finished")


@app.command(help="Redraw every figure and summary from stored results.")
def figures(
    profile: ProfileOption = "laptop",
    results: ResultsOption = Path("results"),
    configs: ConfigsOption = Path("configs"),
) -> None:
    store = ResultStore(results)
    for name in available_experiments(profile, configs):
        experiment: Any = EXPERIMENTS[name]
        metrics = stored_metrics(experiment, load_config(experiment, profile, configs), store)
        if metrics is None:
            typer.echo(f"{name}: no completed run")
            continue
        publish(experiment, metrics, profile, store)
        typer.echo(f"{name}: redrawn")


@app.command(help="Compare 200 random certificates with exact simulation.")
def selfcheck(seed: int = 1_000_000) -> None:
    started = time.perf_counter()
    closest = 0.0
    for offset in range(SELFCHECK_INSTANCES):
        instance = random_instance(seed + offset)
        result = instance.solve()
        error = abs(result.estimate - instance.exact())
        if error > result.half_width:
            typer.echo(f"instance {seed + offset} breaks its certificate")
            raise typer.Exit(1)
        if result.half_width > 1e-6:
            closest = float(np.maximum(closest, error / result.half_width))
    elapsed = time.perf_counter() - started
    typer.echo(f"{SELFCHECK_INSTANCES} certificates hold ({elapsed:.1f} s)")
    typer.echo(f"the closest call used {closest:.1%} of its half-width")


@app.command(help="Refresh the README numbers from results/summary.json.")
def readme(path: Path = Path("README.md"), results: ResultsOption = Path("results")) -> None:
    refresh_readme(path, results / "summary.json")


if __name__ == "__main__":
    app()
