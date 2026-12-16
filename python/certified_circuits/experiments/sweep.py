from __future__ import annotations

import json
import multiprocessing
import os
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from pydantic import BaseModel

from certified_circuits.experiments.base import Context, Experiment
from certified_circuits.experiments.registry import EXPERIMENTS
from certified_circuits.oracle import reuse_compilations
from certified_circuits.store import ResultStore
from certified_circuits.train import ModelLibrary, ModelSpec

Announce = Callable[[str], None]
SINGLE_THREADED = {
    "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
    "NPROC": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}


def load_config(experiment: Experiment[Any, Any], profile: str, configs: Path) -> BaseModel:
    path = configs / profile / f"{experiment.name.lower()}.yaml"
    config: BaseModel = experiment.config_type.model_validate(
        yaml.safe_load(path.read_text()) or {}
    )
    return config


def _train(spec: ModelSpec, root: Path, cache: Path) -> str:
    reuse_compilations(cache / "xla")
    trained = ModelLibrary(root, cache).get(spec)
    return f"accuracy {trained.test_accuracy:.3f} in {trained.seconds:.0f} s"


def train_all(
    specs: Iterable[ModelSpec], library: ModelLibrary, workers: int, announce: Announce
) -> None:
    pending = [spec for spec in dict.fromkeys(specs) if not library.path(spec).exists()]
    if not pending:
        return
    for qubits in {spec.qubits for spec in pending if spec.task == "cluster"}:
        ModelSpec(family="qcnn", task="cluster", qubits=qubits, depth=1).dataset(library.cache)
    os.environ.update(SINGLE_THREADED)
    announce(f"training {len(pending)} models with {workers} workers")
    started = time.perf_counter()
    context = multiprocessing.get_context("spawn")
    cache = library.cache or Path("results/cache")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = {pool.submit(_train, spec, library.root, cache): spec for spec in pending}
        for done, future in enumerate(as_completed(futures), start=1):
            elapsed = (time.perf_counter() - started) / 60
            identity = futures[future].identity
            announce(f"[{done}/{len(pending)}] {identity}: {future.result()} ({elapsed:.1f} min)")


def run_experiment(
    experiment: Experiment[Any, Any], config: BaseModel, context: Context, announce: Announce
) -> pl.DataFrame:
    train_all(experiment.models(config), context.library, context.workers, announce)
    reuse_compilations(context.store.cache / "xla")
    frames, started = [], time.perf_counter()
    jobs = experiment.jobs(config)
    for index, job in enumerate(jobs, start=1):
        fresh = not context.store.completed(experiment.collection, job)
        frames.append(experiment.run(job, context))
        if fresh:
            elapsed = (time.perf_counter() - started) / 60
            announce(f"{experiment.name} [{index}/{len(jobs)}] ({elapsed:.1f} min)")
    return pl.concat(frames)


def stored_metrics(
    experiment: Experiment[Any, Any], config: BaseModel, store: ResultStore
) -> pl.DataFrame | None:
    jobs = experiment.jobs(config)
    if not all(store.completed(experiment.collection, job) for job in jobs):
        return None
    return pl.concat([store.metrics(experiment.collection, job) for job in jobs])


def publish(
    experiment: Experiment[Any, Any], metrics: pl.DataFrame, profile: str, store: ResultStore
) -> None:
    experiment.draw(metrics, store.root / "figures" / profile)
    path = store.root / "summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    summary.setdefault(profile, {})[experiment.name] = experiment.summarize(metrics)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")


def available_experiments(profile: str, configs: Path) -> list[str]:
    return [name for name in EXPERIMENTS if (configs / profile / f"{name.lower()}.yaml").exists()]
