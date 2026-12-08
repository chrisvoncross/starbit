"""Die Schichten. Kausal über die Blöcke. Im Block sieht der Satz seine eigene Zahl nicht."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class Decoder(nn.Module):
    def __init__(self, width: int = 32, layers: int = 2, heads: int = 4) -> None:
        super().__init__()
        if width % heads or layers < 1:
            raise ValueError("width, layers, and heads must fit")
        self.layers = nn.ModuleList(Layer(width, heads) for _ in range(layers))

    def forward(self, hidden: Tensor, allowed: Tensor) -> Tensor:
        for layer in self.layers:
            hidden = layer(hidden, allowed)
        return hidden


class Layer(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.up = nn.Linear(width, width * 4)
        self.down = nn.Linear(width * 4, width)

    def forward(self, hidden: Tensor, allowed: Tensor) -> Tensor:
        hidden, _key, _value = self.fold(hidden, allowed)
        return hidden

    def fold(self, hidden: Tensor, allowed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """The same hidden as ``forward``, plus the keys and values of these rows."""
        return self._attend(hidden, allowed, None, None)

    def more(self, hidden: Tensor, allowed: Tensor, key_past: Tensor, value_past: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """``hidden`` is the new rows. The past keys stay. The returned keys are only the new rows."""
        return self._attend(hidden, allowed, key_past, value_past)

    def _attend(self, hidden: Tensor, allowed: Tensor, key_past: Tensor | None, value_past: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
        normed = self.norm1(hidden)
        batch, length, width = normed.shape
        head = width // self.heads

        def split(tensor: Tensor) -> Tensor:
            return tensor.view(batch, length, self.heads, head).transpose(1, 2)

        query, key, value = split(self.q(normed)), split(self.k(normed)), split(self.v(normed))
        seen_key = key if key_past is None else torch.cat((key_past, key), dim=2)
        seen_value = value if value_past is None else torch.cat((value_past, value), dim=2)
        mask = allowed.unsqueeze(1)
        mixed = torch.nn.functional.scaled_dot_product_attention(query, seen_key, seen_value, attn_mask=mask)
        mixed = mixed.transpose(1, 2).contiguous().view(batch, length, width)
        hidden = hidden + self.out(mixed)
        fed = self.norm2(hidden)
        return hidden + self.down(torch.nn.functional.gelu(self.up(fed))), key, value
