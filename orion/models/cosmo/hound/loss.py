"""Der Verlust. Kreuzentropie unter einem Gewicht, und der Fehler der Zahl."""

from __future__ import annotations

import torch
from torch import Tensor


def loss(grip: Tensor, target: Tensor, number: Tensor, truth: Tensor, weight: Tensor, sharp: float = 1.0) -> Tensor:
    """``sharp`` is open. A block whose number was not expected teaches less."""
    if sharp <= 0:
        raise ValueError("the sharpness is declared")
    ce = torch.nn.functional.cross_entropy(grip, target, reduction="none")
    err = (number - truth).abs().mean(dim=-1)
    gate = torch.exp(-(err.detach() ** 2) / (2.0 * sharp * sharp))
    scale = weight.clamp_min(0) * gate
    return (scale * ce).mean() + (gate * err).mean()
