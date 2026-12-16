from typing import Any

def certify_many(
    requests: list[str],
    budget: str,
    workers: int,
    initial_states: list[list[Any]] | None = None,
) -> list[str]: ...
def certify_fixed(
    requests: list[str],
    settings: str,
    method: str,
    workers: int,
    initial_states: list[list[Any]] | None = None,
) -> list[str]: ...
def verify_certificate(text: str) -> None: ...
def modeled_seconds(cost: str) -> float: ...
