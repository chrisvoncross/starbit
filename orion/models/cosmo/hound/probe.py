"""Die Zählung an zurückgehaltenen Blöcken. Sie kostet keinen Blick."""

from __future__ import annotations

import torch

from orion.models.cosmo.hound.encode import sequence
from orion.models.cosmo.hound.net import Net
from orion.models.cosmo.trace.block import Block


def probe(net: Net, blocks: list[Block]) -> dict[str, float]:
    if not blocks:
        return {"cross": 0.0, "number": 0.0}
    net.eval()
    ids, values, missing, allowed = sequence(blocks)
    with torch.no_grad():
        grip, number = net(ids, values, missing, allowed)
        target = ids[0, 1:].clamp(max=grip.shape[-1] - 1)
        cross = torch.nn.functional.cross_entropy(grip[0, :-1], target)
        err = number[0, :-1].abs().mean()
    return {"cross": float(cross), "number": float(err)}
