"""One weight set. It fits the rows it is given and then freezes."""

from __future__ import annotations

import numpy as np
import torch

from orion.models.nova.fit.head import Head, order


class Stand:
    def __init__(self, length: int, channels: int, steps: int, lr: float, seed: int):
        if length < 1 or channels < 1:
            raise ValueError("the window has a length and channels")
        if steps < 1 or lr <= 0.0:
            raise ValueError("the fit takes a positive step count and learning rate")
        torch.manual_seed(seed)
        self.length = length
        self.channels = channels
        self.steps = steps
        self.lr = lr
        self.head = Head(length * channels + 1)
        self._frozen = False
        self.taken = 0

    def fit(
        self,
        features: np.ndarray,
        scale: np.ndarray,
        target: np.ndarray,
        weight: np.ndarray | None = None,
        tol: float | None = None,
        patience: int = 40,
    ) -> None:
        if self._frozen:
            raise RuntimeError("a frozen stand does not fit")
        packed, unit, y = _tensors(features, scale, target, self.length, self.channels)
        row_weight = _weight(weight, int(y.shape[0]))
        _start_at_median(self.head, y, row_weight)
        opt = torch.optim.Adam(self.head.parameters(), lr=self.lr)
        self.head.train()
        best = tuple(param.detach().clone() for param in self.head.parameters())
        best_loss = _value(self, packed, unit, y, row_weight)
        stall = 0
        taken = 0
        for _ in range(self.steps):
            opt.zero_grad()
            loss = _weighted(_pinball(self._ticks(packed, unit), y), row_weight)
            loss.backward()
            opt.step()
            taken += 1
            if tol is None:
                continue
            value = _value(self, packed, unit, y, row_weight)
            if value < best_loss - tol:
                best_loss = value
                best = tuple(param.detach().clone() for param in self.head.parameters())
                stall = 0
            else:
                stall += 1
                if stall >= patience:
                    break
        if tol is not None:
            with torch.no_grad():
                for param, saved in zip(self.head.parameters(), best):
                    param.copy_(saved)
        self.taken = taken
        self.head.eval()
        for param in self.head.parameters():
            param.requires_grad_(False)
        self._frozen = True

    def predict(self, features: np.ndarray, scale: np.ndarray) -> np.ndarray:
        if not self._frozen:
            raise RuntimeError("the exam reads a frozen stand")
        packed, unit, _ = _tensors(features, scale, None, self.length, self.channels)
        with torch.no_grad():
            return self._ticks(packed, unit).detach().cpu().numpy().astype(np.float64)

    def _ticks(self, packed: torch.Tensor, unit: torch.Tensor) -> torch.Tensor:
        return order(self.head(packed) * unit.unsqueeze(1) + self.head.offset)

    def weights(self) -> tuple[torch.Tensor, ...]:
        return tuple(param.detach().cpu().clone() for param in self.head.parameters())


def _value(stand: Stand, packed: torch.Tensor, unit: torch.Tensor, y: torch.Tensor, weight: torch.Tensor | None) -> float:
    with torch.no_grad():
        return float(_weighted(_pinball(stand._ticks(packed, unit), y), weight))


def _start_at_median(head: Head, target: torch.Tensor, weight: torch.Tensor | None) -> None:
    """The empty memory is the weighted median. The linear map starts at zero."""

    with torch.no_grad():
        head.linear.weight.zero_()
        head.linear.bias.zero_()
        for column in range(2):
            head.offset[column] = _weighted_median(target[:, column], weight)


def _weighted_median(values: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    if weight is None:
        return values.median()
    order = torch.argsort(values)
    passed = torch.cumsum(weight[order], dim=0)
    index = int(torch.searchsorted(passed, torch.tensor(0.5, device=passed.device)).item())
    index = min(max(index, 0), int(values.shape[0]) - 1)
    return values[order][index]


def _pinball(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    gap = target - pred
    return torch.where(gap >= 0.0, 0.5 * gap, -0.5 * gap)


def _weight(weight: np.ndarray | None, rows: int) -> torch.Tensor | None:
    if weight is None:
        return None
    values = np.asarray(weight, dtype=np.float32)
    if values.shape != (rows,) or not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("each row has a finite non-negative weight")
    total = float(values.sum())
    if total <= 0.0:
        raise ValueError("the weights have a positive total")
    return torch.from_numpy(values / total)


def _weighted(loss: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    per_row = loss.mean(dim=1)
    if weight is None:
        return per_row.mean()
    return (per_row * weight).sum()


def _tensors(
    features: np.ndarray,
    scale: np.ndarray,
    target: np.ndarray | None,
    length: int,
    channels: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    values = np.asarray(features, dtype=np.float32)
    unit = np.asarray(scale, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (length, channels):
        raise ValueError("rows do not match this stand")
    if unit.shape != (values.shape[0],) or not np.isfinite(unit).all() or np.any(unit <= 0.0):
        raise ValueError("each row has a positive scale")
    flat = torch.from_numpy(values.reshape(values.shape[0], -1))
    packed = torch.cat([flat, torch.from_numpy(unit)[:, None]], dim=1)
    y = None
    if target is not None:
        y_np = np.asarray(target, dtype=np.float32)
        if y_np.shape != (values.shape[0], 2):
            raise ValueError("each row has two distances")
        y = torch.from_numpy(y_np)
    return packed, torch.from_numpy(unit), y
