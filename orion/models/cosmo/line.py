"""Die Bremse. Eine Quantilregression bei 0.5 auf dem Bild. Vorn angepasst, hinten gezählt."""

from __future__ import annotations

import torch
from torch import Tensor


def fit(features: Tensor, target: Tensor, steps: int = 800, lr: float = 0.05) -> Tensor:
    """Weights, then the offset. Pinball at 0.5 is the absolute error.

    The step count and the rate are a start. Later hours do not choose them.
    """
    if features.ndim != 2 or target.ndim != 1 or features.shape[0] != target.shape[0]:
        raise ValueError("a line fits rows of numbers")
    if features.shape[0] < 1:
        raise ValueError("a line needs a row")
    width = features.shape[1]
    center = features.median(dim=0).values
    spread = (features - center).abs().median(dim=0).values.clamp_min(1e-6)
    scaled = (features - center) / spread
    weight = torch.zeros(width, dtype=features.dtype, requires_grad=True)
    offset = torch.zeros((), dtype=features.dtype, requires_grad=True)
    opt = torch.optim.Adam([weight, offset], lr=lr)
    for _ in range(steps):
        pred = scaled @ weight + offset
        loss = (pred - target).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    raw = (weight.detach() / spread).reshape(-1)
    base = offset.detach() - (raw * center).sum()
    return torch.cat((raw, base.reshape(1)))


def predict(weight: Tensor, features: Tensor) -> Tensor:
    return features @ weight[:-1] + weight[-1]


def residual(weight: Tensor, features: Tensor, target: Tensor) -> Tensor:
    return (predict(weight, features) - target).abs()
