"""One layer onto the prototype id. The coder is not a parameter. The error is not a target."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class Project(nn.Module):
    def __init__(self, dim: int, n_ids: int, seed: int):
        super().__init__()
        if dim < 1 or n_ids < 1:
            raise ValueError("the projector maps a vector onto a prototype")
        torch.manual_seed(seed)
        self.linear = nn.Linear(dim, n_ids)
        self._frozen = False

    def fit(self, vectors: np.ndarray, ids: np.ndarray, steps: int = 80, lr: float = 1e-1) -> None:
        if self._frozen:
            raise RuntimeError("a frozen projector does not fit")
        if steps < 1 or lr <= 0.0:
            raise ValueError("the fit takes a positive step count and learning rate")
        values = np.asarray(vectors, dtype=np.float32)
        target = np.asarray(ids, dtype=np.int64)
        if values.ndim != 2 or values.shape[1] != self.linear.in_features:
            raise ValueError("rows do not match this projector")
        if target.shape != (values.shape[0],) or target.size == 0 or int(target.max()) >= self.linear.out_features:
            raise ValueError("each window has one prototype id")
        packed = torch.from_numpy(values)
        labels = torch.from_numpy(target)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        self.train()
        for _ in range(steps):
            opt.zero_grad()
            nn.functional.cross_entropy(self.linear(packed), labels).backward()
            opt.step()
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)
        self._frozen = True

    def vector(self, vectors: np.ndarray) -> np.ndarray:
        if not self._frozen:
            raise RuntimeError("the message reads a frozen projector")
        values = np.asarray(vectors, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self.linear.in_features:
            raise ValueError("rows do not match this projector")
        with torch.no_grad():
            logits = self.linear(torch.from_numpy(values))
        return logits.detach().cpu().numpy().astype(np.float64)

    def ids(self, vectors: np.ndarray) -> np.ndarray:
        return np.argmax(self.vector(vectors), axis=1).astype(np.int64)
