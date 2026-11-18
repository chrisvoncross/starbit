"""Vectors in, one prototype id out. sklearn stays in this file."""

from __future__ import annotations

import numpy as np


class Prototypes:
    """The fitted bodies. Callers see ids, not the library."""

    def __init__(self, model, ids: np.ndarray):
        self._model = model
        self.ids = np.asarray(ids, dtype=np.int64)
        self.k = int(model.n_clusters)

    def predict(self, vectors: np.ndarray) -> np.ndarray:
        values = np.asarray(vectors, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != int(self._model.n_features_in_):
            raise ValueError("rows do not match these prototypes")
        return np.asarray(self._model.predict(values), dtype=np.int64)


def assign(vectors: np.ndarray, k: int, seed: int) -> Prototypes:
    """Mini-batch k-means on the learn-hour vectors."""

    from sklearn.cluster import MiniBatchKMeans

    values = np.asarray(vectors, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError("prototypes need more than one window")
    if int(k) < 1:
        raise ValueError("k is at least one")
    clusters = min(int(k), int(values.shape[0]))
    model = MiniBatchKMeans(
        n_clusters=clusters,
        random_state=int(seed),
        n_init=1,
        batch_size=max(clusters, min(256, int(values.shape[0]))),
    )
    model.fit(values)
    return Prototypes(model, model.predict(values))
