from __future__ import annotations

import json
import os
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

import certified_circuits._core as core
from certified_circuits.circuits import BoundCircuit, ObservableTerms
from certified_circuits.data.base import MpsTensors

MethodName = Literal["state_only", "operator_only", "meet_in_the_middle", "product"]
METHODS: tuple[MethodName, ...] = ("state_only", "operator_only", "meet_in_the_middle", "product")


NormBound = dict[str, dict[str, int]] | Literal["absolute_sum"]
Goal = dict[str, float] | Literal["label"]


def cliques(pool: int) -> NormBound:
    return {"cliques": {"pool": pool}}


def half_width(target: float) -> Goal:
    return {"half_width": target}


class Budget(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    goal: Goal = "label"
    max_bond: int = 128
    max_terms: int = 500_000
    seconds: float = 60.0
    norm_bound: NormBound = cliques(48)
    free_meeting: bool = True
    cross_terms: bool = True
    patience: float = 1.0


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_bond: int
    cutoff: float
    max_terms: int = 500_000
    norm_bound: NormBound = cliques(48)


class Result(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: int | None
    estimate: float
    half_width: float
    meeting_layer: int | None
    breakdown: dict[str, float] | None
    ledger: list[dict[str, Any]]
    cost: dict[str, int]
    modeled_seconds: float
    cpu_seconds: float
    certificate: dict[str, Any] | None
    levels: int = 1

    @property
    def certified(self) -> bool:
        return self.label is not None

    @property
    def interval(self) -> tuple[float, float]:
        return self.estimate - self.half_width, self.estimate + self.half_width


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) // 2)


def _request(circuit: BoundCircuit, observable: ObservableTerms, threshold: float) -> str:
    return json.dumps(
        {"circuit": circuit.payload(), "observable": observable, "threshold": threshold}
    )


def _contiguous(states: list[MpsTensors] | None) -> list[MpsTensors] | None:
    if states is None:
        return None
    return [[np.ascontiguousarray(t, dtype=np.complex128) for t in state] for state in states]


def _planned(reply: dict[str, Any]) -> Result:
    best = reply["best"]
    return Result(
        label=reply["label"],
        estimate=0.5 * (reply["lower"] + reply["upper"]),
        half_width=0.5 * (reply["upper"] - reply["lower"]),
        meeting_layer=best and best["meeting"]["layer"],
        breakdown=reply["breakdown"],
        ledger=best["ledger"] if best else [],
        cost=reply["cost"],
        modeled_seconds=reply["modeled_seconds"],
        cpu_seconds=reply["cpu_seconds"],
        certificate=best,
        levels=reply["levels"],
    )


def _fixed(reply: dict[str, Any]) -> Result:
    extras = ("breakdown", "modeled_seconds", "cpu_seconds")
    certificate = {key: value for key, value in reply.items() if key not in extras}
    return Result(
        label=reply["label"],
        estimate=reply["estimate"],
        half_width=reply["half_width"],
        meeting_layer=reply["meeting"]["layer"],
        breakdown=reply["breakdown"],
        ledger=reply["ledger"],
        cost=reply["cost"],
        modeled_seconds=reply["modeled_seconds"],
        cpu_seconds=reply["cpu_seconds"],
        certificate=certificate,
    )


def certify_batch(
    circuits: list[BoundCircuit],
    observable: ObservableTerms,
    threshold: float = 0.0,
    budget: Budget | None = None,
    initial_states: list[MpsTensors] | None = None,
    workers: int | None = None,
) -> list[Result]:
    replies = core.certify_many(
        [_request(circuit, observable, threshold) for circuit in circuits],
        (budget or Budget()).model_dump_json(),
        workers or default_workers(),
        _contiguous(initial_states),
    )
    return [_planned(json.loads(reply)) for reply in replies]


def certify(
    circuit: BoundCircuit,
    observable: ObservableTerms,
    threshold: float = 0.0,
    budget: Budget | None = None,
    initial_state: MpsTensors | None = None,
) -> Result:
    states = None if initial_state is None else [initial_state]
    return certify_batch([circuit], observable, threshold, budget, states, workers=1)[0]


def certify_fixed(
    circuits: list[BoundCircuit],
    observable: ObservableTerms,
    settings: Settings,
    method: MethodName = "product",
    threshold: float = 0.0,
    initial_states: list[MpsTensors] | None = None,
    workers: int | None = None,
) -> list[Result]:
    replies = core.certify_fixed(
        [_request(circuit, observable, threshold) for circuit in circuits],
        settings.model_dump_json(),
        method,
        workers or default_workers(),
        _contiguous(initial_states),
    )
    return [_fixed(json.loads(reply)) for reply in replies]


def verify(certificate: dict[str, Any]) -> None:
    core.verify_certificate(json.dumps(certificate))
