"""Near the learned place the head speaks. Far from it, the learn-hour center speaks."""

from __future__ import annotations

import numpy as np


class Gate:
    def __init__(self):
        self.center: np.ndarray | None = None
        self.radius: float | None = None

    def fit(self, vectors: np.ndarray) -> None:
        points = np.asarray(vectors, dtype=np.float64)
        if points.ndim != 2 or points.shape[0] < 1:
            raise ValueError("the gate sees the learn-hour vectors")
        center = points.mean(axis=0)
        distance = np.linalg.norm(points - center, axis=1)
        self.center = center
        self.radius = float(distance.max())

    def open(self, vectors: np.ndarray) -> np.ndarray:
        if self.center is None or self.radius is None:
            raise RuntimeError("the gate is fit on the learn hours")
        points = np.asarray(vectors, dtype=np.float64)
        distance = np.linalg.norm(points - self.center, axis=1)
        return distance <= self.radius + 1e-6
