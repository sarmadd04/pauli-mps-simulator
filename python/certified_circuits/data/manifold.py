from __future__ import annotations

import numpy as np

from certified_circuits.data.base import Dataset, Split

LATENT = 6
HIDDEN = 16
POINTS = 1000
TRAIN_POINTS = 700


def hidden_manifold(features: int, seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(POINTS, LATENT))
    folding = rng.normal(size=(LATENT, features))
    inputs = np.tanh(latent @ folding / np.sqrt(LATENT))
    first, second = rng.normal(size=(LATENT, HIDDEN)), rng.normal(size=HIDDEN)
    scores = np.tanh(latent @ first / np.sqrt(LATENT)) @ second
    labels = np.where(scores > np.median(scores), 1, -1)
    return Dataset(
        "manifold",
        Split(inputs[:TRAIN_POINTS], labels[:TRAIN_POINTS]),
        Split(inputs[TRAIN_POINTS:], labels[TRAIN_POINTS:]),
    )
