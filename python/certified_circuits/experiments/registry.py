from __future__ import annotations

from typing import Any

from certified_circuits.experiments.base import Experiment
from certified_circuits.experiments.e1_soundness import Soundness
from certified_circuits.experiments.e2_methods import Methods
from certified_circuits.experiments.e3_families import Families
from certified_circuits.experiments.e4_scaling import Scaling
from certified_circuits.experiments.e5_depth import UsefulDepth
from certified_circuits.experiments.e6_beyond import Beyond
from certified_circuits.experiments.e7_ablation import Ablation
from certified_circuits.experiments.e8_reference import Reference
from certified_circuits.experiments.e9_bandwidth import Bandwidth

EXPERIMENTS: dict[str, Experiment[Any, Any]] = {
    experiment.name: experiment
    for experiment in (
        Soundness(),
        Methods(),
        Families(),
        Scaling(),
        UsefulDepth(),
        Beyond(),
        Ablation(),
        Reference(),
        Bandwidth(),
    )
}
