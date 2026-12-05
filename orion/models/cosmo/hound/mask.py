"""Die Maske. Ein Tensor aus der Grammatik. ``ask`` steht nicht darin."""

from __future__ import annotations

import torch
from torch import Tensor

from orion.models.cosmo.grammar import mask_bits


def table() -> Tensor:
    return torch.tensor(mask_bits(), dtype=torch.bool)
