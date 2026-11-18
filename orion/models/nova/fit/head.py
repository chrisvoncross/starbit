"""Pinball head for the two distances. The hour is not an input."""

from __future__ import annotations

import torch
from torch import nn


class Head(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        if width < 2:
            raise ValueError("the head reads the window and the scale")
        self.linear = nn.Linear(width, 2)
        self.offset = nn.Parameter(torch.zeros(2))

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        return self.linear(packed)


def order(distances: torch.Tensor) -> torch.Tensor:
    """Move the two distances, in ticks, until high is at least low."""

    deficit = torch.relu(-(distances[:, 0] + distances[:, 1]))
    return distances + deficit.unsqueeze(1) / 2.0
