"""Pinball on the distances, and a second term that pulls one window's two views together."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from orion.models.nova.fit.coder import Coder, StateCoder
from orion.models.nova.fit.gate import Gate
from orion.models.nova.fit.head import Head, order
from orion.models.nova.fit.stand import _pinball, _start_at_median, _weight, _weighted


class Place:
    """One weight set: coder, gate, and head. It freezes after the fit."""

    def __init__(self, length: int, channels: int, steps: int, lr: float, seed: int, kind: str, dim: int = 8):
        if kind not in ("short", "state"):
            raise ValueError("the coder is the short map or the long state")
        if steps < 1 or lr <= 0.0:
            raise ValueError("the fit takes a positive step count and learning rate")
        torch.manual_seed(seed)
        self.kind = kind
        self.steps = steps
        self.lr = lr
        self.coder = Coder(length, channels, dim) if kind == "short" else StateCoder(length, channels, dim)
        self.head = Head(dim + 1)
        self.gate = Gate()
        self._frozen = False
        self.taken = 0
        if kind == "state":
            self.head.cuda()

    def fit(
        self,
        features: np.ndarray,
        scale: np.ndarray,
        target: np.ndarray,
        weight: np.ndarray | None = None,
        tol: float | None = None,
        patience: int = 20,
    ) -> None:
        if self._frozen:
            raise RuntimeError("a frozen stand does not fit")
        packed, unit, y, row_weight = _batch(features, scale, target, weight, self.coder)
        _start_at_median(self.head, y, row_weight)
        opt = torch.optim.Adam(list(self.coder.parameters()) + list(self.head.parameters()), lr=self.lr)
        self.coder.train()
        self.head.train()
        best = _snapshot(self)
        best_loss = _pinball_value(self, packed, unit, y, row_weight)
        stall = 0
        taken = 0
        for _ in range(self.steps):
            opt.zero_grad()
            vector = self.coder(packed)
            pinball = _weighted(_pinball(_ticks(self.head, vector, unit), y), row_weight)
            pulled = contrast(vector, self.coder(_view(packed)))
            (pinball + pulled).backward()
            opt.step()
            taken += 1
            if tol is None:
                continue
            value = _pinball_value(self, packed, unit, y, row_weight)
            if value < best_loss - tol:
                best_loss = value
                best = _snapshot(self)
                stall = 0
            else:
                stall += 1
                if stall >= patience:
                    break
        if tol is not None:
            _restore(self, best)
        self.taken = taken
        self._close(packed)
        self._frozen = True

    def predict(self, features: np.ndarray, scale: np.ndarray, symbols: np.ndarray, medians: dict[int, np.ndarray]) -> np.ndarray:
        if not self._frozen:
            raise RuntimeError("the exam reads a frozen stand")
        packed, unit, _, _ = _batch(features, scale, None, None, self.coder)
        with torch.no_grad():
            vector = self.coder(packed)
            ticks = _ticks(self.head, vector, unit).detach().cpu().numpy().astype(np.float64)
            points = vector.detach().cpu().numpy().astype(np.float64)
        opened = self.gate.open(points)
        names = np.asarray(symbols)
        for row in np.flatnonzero(~opened):
            ticks[row] = medians[int(names[row])]
        return ticks

    def encode(self, features: np.ndarray, scale: np.ndarray) -> np.ndarray:
        if not self._frozen:
            raise RuntimeError("the exam reads a frozen stand")
        packed, _, _, _ = _batch(features, scale, None, None, self.coder)
        with torch.no_grad():
            return self.coder(packed).detach().cpu().numpy().astype(np.float64)

    def weights(self) -> tuple[torch.Tensor, ...]:
        coder = tuple(param.detach().cpu().clone() for param in self.coder.parameters())
        head = tuple(param.detach().cpu().clone() for param in self.head.parameters())
        return coder + head

    def _close(self, packed: torch.Tensor) -> None:
        self.coder.eval()
        self.head.eval()
        with torch.no_grad():
            points = self.coder(packed).detach().cpu().numpy().astype(np.float64)
        self.gate.fit(points)
        for module in (self.coder, self.head):
            for param in module.parameters():
                param.requires_grad_(False)


def contrast(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """One window's two views against the other windows in the batch."""

    if left.shape != right.shape or left.ndim != 2 or left.shape[0] < 2:
        raise ValueError("the contrast sees two views of at least two windows")
    anchor = nn.functional.normalize(left, dim=1)
    paired = nn.functional.normalize(right, dim=1)
    logits = anchor @ paired.T / 0.1
    labels = torch.arange(left.shape[0], device=left.device)
    return nn.functional.cross_entropy(logits, labels)


def _view(features: torch.Tensor) -> torch.Tensor:
    copied = features.clone()
    copied[:, 0, :] = 0.0
    return copied


def _ticks(head: Head, vector: torch.Tensor, unit: torch.Tensor) -> torch.Tensor:
    packed = torch.cat([vector, unit[:, None]], dim=1)
    return order(head(packed) * unit[:, None] + head.offset)


def _batch(features, scale, target, weight, coder):
    values = np.asarray(features, dtype=np.float32)
    unit = np.asarray(scale, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (coder.length, coder.channels):
        raise ValueError("rows do not match this coder")
    if unit.shape != (values.shape[0],) or np.any(unit <= 0.0):
        raise ValueError("each row has a positive scale")
    device = next(coder.parameters()).device
    packed = torch.from_numpy(values).to(device)
    scale_tensor = torch.from_numpy(unit).to(device)
    y = None
    if target is not None:
        y_np = np.asarray(target, dtype=np.float32)
        if y_np.shape != (values.shape[0], 2):
            raise ValueError("each row has two distances")
        y = torch.from_numpy(y_np).to(device)
    row_weight = None if weight is None else _weight(weight, values.shape[0]).to(device)
    return packed, scale_tensor, y, row_weight


def _pinball_value(place: Place, packed, unit, y, weight) -> float:
    with torch.no_grad():
        ticks = _ticks(place.head, place.coder(packed), unit)
        return float(_weighted(_pinball(ticks, y), weight))


def _snapshot(place: Place) -> tuple[torch.Tensor, ...]:
    return tuple(param.detach().clone() for param in list(place.coder.parameters()) + list(place.head.parameters()))


def _restore(place: Place, saved: tuple[torch.Tensor, ...]) -> None:
    params = list(place.coder.parameters()) + list(place.head.parameters())
    with torch.no_grad():
        for param, value in zip(params, saved):
            param.copy_(value)
