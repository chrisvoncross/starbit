"""Das Langzeitgedächtnis. Schreiben nach Überraschung. Es kommt zuletzt und ist hier nicht angeschlossen."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class Memory(nn.Module):
    def __init__(self, width: int = 16) -> None:
        super().__init__()
        self.map = nn.Linear(width, width, bias=False)

    def read(self, query: Tensor) -> Tensor:
        return self.map(query)

    def write(self, query: Tensor, value: Tensor, rate: float = 0.1) -> float:
        pred = self.map(query)
        loss = (pred - value).pow(2).mean()
        grads = torch.autograd.grad(loss, list(self.map.parameters()))
        surprise = float(sum(grad.detach().pow(2).sum() for grad in grads))
        with torch.no_grad():
            for param, grad in zip(self.map.parameters(), grads):
                param -= rate * grad
        return surprise
