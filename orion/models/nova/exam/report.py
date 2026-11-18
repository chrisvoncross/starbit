"""The message to the next write: neighborhood, its error, the gate on each steer row."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from orion.models.nova.exam.score import pinball
from orion.models.nova.store import Neighborhood


@dataclass(frozen=True)
class Message:
    neighborhoods: tuple[Neighborhood, ...]
    opened: np.ndarray
    steer_pinball: float


def report(ids: np.ndarray, target: np.ndarray, pred: np.ndarray, opened: np.ndarray) -> Message:
    """Group the steer rows. This does not fit and does not keep."""

    names = np.asarray(ids, dtype=np.int64)
    y = np.asarray(target, dtype=np.float64)
    guess = np.asarray(pred, dtype=np.float64)
    door = np.asarray(opened, dtype=bool)
    if names.shape != (y.shape[0],) or y.shape != guess.shape or door.shape != names.shape:
        raise ValueError("each steer row has one neighborhood, two distances, and one gate")
    if names.size == 0:
        raise ValueError("the steer hour has a row")
    hoods = tuple(
        Neighborhood(int(ident), pinball(y[names == ident], guess[names == ident]), int(np.sum(names == ident)))
        for ident in sorted(set(names.tolist()))
    )
    return Message(hoods, door, pinball(y, guess))
