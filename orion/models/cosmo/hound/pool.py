"""Die Menge. Namen und Zahlen hinein, ein Vektor heraus. Ohne Stellen."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from orion.models.cosmo.grammar import vocab


class Pool(nn.Module):
    def __init__(self, width: int = 32, heads: int = 4) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width and heads must fit")
        self.width = width
        size = len(vocab()) + 1
        self.embed = nn.Embedding(size, width)
        self.scale = nn.Parameter(torch.zeros(size, width))
        self.mark = nn.Parameter(torch.zeros(width))
        self.query = nn.Parameter(torch.zeros(1, 1, width))
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        nn.init.normal_(self.query, std=0.02)

    def forward(self, names: list[str], values: list[float | None]) -> Tensor:
        if not names:
            return self.mark
        index = {name: pos for pos, name in enumerate(vocab())}
        ids = torch.tensor([index.get(name, len(vocab())) for name in names])
        raw = torch.tensor([0.0 if value is None else float(value) for value in values], dtype=self.mark.dtype)
        missing = torch.tensor([value is None for value in values]).unsqueeze(-1)
        hidden = self.embed(ids) + raw.unsqueeze(-1) * self.scale[ids]
        hidden = torch.where(missing, self.mark, hidden)
        pooled, _ = self.attn(self.query, hidden.unsqueeze(0), hidden.unsqueeze(0))
        return pooled.squeeze(0).squeeze(0)
