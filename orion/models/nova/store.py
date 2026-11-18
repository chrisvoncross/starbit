"""Kept rounds and rejected rounds. The writer reads both."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from orion.models.nova.write.spec import Spec


@dataclass(frozen=True)
class Neighborhood:
    ident: int
    error: float
    rows: int


@dataclass(frozen=True)
class Round:
    spec: Spec
    model: float
    baseline: float
    keep: bool
    steer_base: float
    neighborhoods: tuple[Neighborhood, ...]
    weights: tuple[np.ndarray, ...]
    projected: np.ndarray
    opened: np.ndarray


class Stores:
    def __init__(self) -> None:
        self.kept: list[Round] = []
        self.rejected: list[Round] = []

    def add(self, item: Round) -> None:
        if item.keep:
            self.kept.append(item)
        else:
            self.rejected.append(item)
