"""Der Sucher als Modul. Breite, Tiefe und Lernrate bleiben Parameter."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from orion.models.cosmo.grammar import vocab
from orion.models.cosmo.hound.decoder import Decoder
from orion.models.cosmo.hound.encode import mark, sequence, size
from orion.models.cosmo.hound.pool import Pool
from orion.models.cosmo.trace.block import Block


class Net(nn.Module):
    """Causal searcher. The width is a start, not a measured optimum."""

    def __init__(self, width: int = 32, layers: int = 2, heads: int = 4) -> None:
        super().__init__()
        self.width = width
        self.embed = nn.Embedding(size(), width)
        self.value = nn.Parameter(torch.zeros(width))
        self.decoder = Decoder(width, layers, heads)
        self.grip = nn.Linear(width, len(vocab()))
        self.number = nn.Linear(width, 2)
        self.pool = Pool(width, heads)
        self.use_pool = False

    def forward(self, token_ids: Tensor, values: Tensor, missing: Tensor, allowed: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.embed(token_ids) + values.unsqueeze(-1) * self.value
        hidden = torch.where(missing.unsqueeze(-1), self.embed.weight[mark("missing")], hidden)
        hidden = self.decoder(hidden, allowed)
        return self.grip(hidden), self.number(hidden)

    def logits(self, blocks: list[Block], prefix: tuple[str, ...] = ()) -> Tensor:
        self.fit_vocab()
        ids, values, missing, allowed = sequence(blocks, prefix, origin="check")
        grip, _number = self.forward(ids, values, missing, allowed)
        return grip[0, -1]

    def fit_vocab(self) -> None:
        need = len(vocab())
        have = self.grip.out_features
        if need <= have:
            return
        extra = need - have
        embed = nn.Embedding(self.embed.num_embeddings + extra, self.width)
        grown = nn.Linear(self.width, have + extra)
        with torch.no_grad():
            embed.weight[:-extra] = self.embed.weight
            grown.weight[:-extra] = self.grip.weight
            grown.bias[:-extra] = self.grip.bias
        self.embed = embed
        self.grip = grown
