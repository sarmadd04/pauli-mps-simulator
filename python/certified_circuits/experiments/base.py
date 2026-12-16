from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import polars as pl
from pydantic import BaseModel, ConfigDict

from certified_circuits.store import ResultStore
from certified_circuits.train import ModelLibrary, ModelSpec

Summary = dict[str, Any]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


@dataclass(frozen=True)
class Context:
    store: ResultStore
    library: ModelLibrary
    workers: int


class Experiment[C: BaseModel, J: BaseModel](ABC):
    name: ClassVar[str]
    config_type: type[C]

    @property
    def collection(self) -> str:
        return self.name

    def models(self, config: C) -> list[ModelSpec]:
        return []

    @abstractmethod
    def jobs(self, config: C) -> list[J]: ...

    @abstractmethod
    def execute(self, job: J, context: Context) -> pl.DataFrame: ...

    @abstractmethod
    def summarize(self, metrics: pl.DataFrame) -> Summary: ...

    @abstractmethod
    def draw(self, metrics: pl.DataFrame, directory: Path) -> None: ...

    def run(self, job: J, context: Context) -> pl.DataFrame:
        if not context.store.completed(self.collection, job):
            metrics = self.execute(job, context)
            context.store.save(self.collection, job, metrics, f"{self.name}: {len(metrics)} rows")
        return context.store.metrics(self.collection, job)
