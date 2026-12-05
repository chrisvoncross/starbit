"""Die Einbettung. Ein Vektor zum Kandidaten. Sie nennt keinen Griff."""

from __future__ import annotations

import torch
from torch import Tensor


def carry(name: str, width: int) -> Tensor:
    if width < 1:
        raise ValueError("a width is declared")
    vector = torch.zeros(width)
    for index, char in enumerate(name):
        vector[index % width] += (ord(char) % 17) / 17.0
    return vector
