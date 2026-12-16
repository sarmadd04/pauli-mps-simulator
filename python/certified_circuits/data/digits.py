from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from certified_circuits.data.base import Dataset, Split

CLIP = 3.0


def digits38(features: int, seed: int = 0) -> Dataset:
    images, targets = load_digits(return_X_y=True)
    chosen = np.isin(targets, (3, 8))
    labels = np.where(targets[chosen] == 3, 1, -1)
    train_x, test_x, train_y, test_y = train_test_split(
        images[chosen], labels, test_size=0.3, stratify=labels, random_state=seed
    )
    projection = PCA(n_components=features, svd_solver="full").fit(train_x)
    train_z, test_z = projection.transform(train_x), projection.transform(test_x)
    scale = train_z.std(axis=0)
    return Dataset(
        "digits38",
        Split(np.clip(train_z / scale, -CLIP, CLIP), train_y),
        Split(np.clip(test_z / scale, -CLIP, CLIP), test_y),
    )
