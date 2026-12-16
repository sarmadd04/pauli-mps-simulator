from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tempfile
from pathlib import Path
from typing import Any

import jax
import numpy as np
import polars as pl
from pydantic import BaseModel

from certified_circuits import __version__


def run_identity(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{canonical}{__version__}".encode()).hexdigest()[:12]


def describe_environment() -> dict[str, Any]:
    pages = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return {
        "certified_circuits": __version__,
        "python": platform.python_version(),
        "jax": jax.__version__,
        "numpy": np.__version__,
        "cpu": _processor_name(),
        "logical_cores": os.cpu_count(),
        "memory_gb": round(pages / 2**30, 1),
        "system": platform.system(),
        "kernel": platform.release(),
    }


def _processor_name() -> str:
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


class ResultStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    def directory(self, collection: str, job: BaseModel) -> Path:
        return self.root / collection / run_identity(job.model_dump(mode="json"))

    def completed(self, collection: str, job: BaseModel) -> bool:
        return (self.directory(collection, job) / "metrics.parquet").exists()

    def save(self, collection: str, job: BaseModel, metrics: pl.DataFrame, log: str) -> None:
        final = self.directory(collection, job)
        final.parent.mkdir(parents=True, exist_ok=True)
        working = Path(tempfile.mkdtemp(prefix=f".{final.name}-", dir=final.parent))
        try:
            payload = job.model_dump(mode="json")
            (working / "config.json").write_text(json.dumps(payload, indent=2) + "\n")
            (working / "env.json").write_text(json.dumps(describe_environment(), indent=2) + "\n")
            (working / "log.txt").write_text(log + "\n")
            metrics.write_parquet(working / "metrics.parquet")
            if final.exists():
                shutil.rmtree(final)
            working.rename(final)
        except BaseException:
            shutil.rmtree(working, ignore_errors=True)
            raise

    def metrics(self, collection: str, job: BaseModel) -> pl.DataFrame:
        return pl.read_parquet(self.directory(collection, job) / "metrics.parquet")
