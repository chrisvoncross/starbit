"""A short map, and the long xLSTM state beside it. Neither one outputs the distances."""

from __future__ import annotations

import torch
from torch import nn


class Coder(nn.Module):
    """One linear map from the window of changes to a vector."""

    def __init__(self, length: int, channels: int, dim: int):
        super().__init__()
        if length < 1 or channels < 1 or dim < 1:
            raise ValueError("the coder reads a window and writes a vector")
        self.length = length
        self.channels = channels
        self.dim = dim
        self.map = nn.Linear(length * channels, dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[1:] != (self.length, self.channels):
            raise ValueError("rows do not match this coder")
        return self.map(features.reshape(features.shape[0], -1))


class StateCoder(nn.Module):
    """One sLSTM block over a long window. The vector is the last step."""

    def __init__(self, length: int, channels: int, dim: int):
        super().__init__()
        if length < 8 or channels < 1 or dim < 1:
            raise ValueError("the state reads a long window and writes a vector")
        if not torch.cuda.is_available():
            raise RuntimeError("the long cell leaves the plan")
        from xlstm import sLSTMBlockConfig, xLSTMBlockStack, xLSTMBlockStackConfig

        self.length = length
        self.channels = channels
        self.dim = dim
        width = 16
        self.lift = nn.Linear(channels, width)
        self.stack = xLSTMBlockStack(
            xLSTMBlockStackConfig(
                slstm_block=sLSTMBlockConfig(feedforward=None),
                context_length=length,
                num_blocks=1,
                embedding_dim=width,
                slstm_at="all",
            )
        )
        self.pool = nn.Linear(width, dim)
        self.cuda()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[1:] != (self.length, self.channels):
            raise ValueError("rows do not match this coder")
        carried = features if features.is_cuda else features.cuda()
        hidden = self.stack(self.lift(carried))
        return self.pool(hidden[:, -1])
