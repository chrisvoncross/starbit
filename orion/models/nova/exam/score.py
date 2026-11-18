"""Per-symbol pinball, then one vote each. The baseline is the learn-hour median."""

from __future__ import annotations

import numpy as np


def pinball(target: np.ndarray, pred: np.ndarray) -> float:
    """Mean pinball at one half, over both distances and every row."""

    y = np.asarray(target, dtype=np.float64)
    guess = np.asarray(pred, dtype=np.float64)
    if y.shape != guess.shape or y.ndim != 2 or y.shape[1] != 2:
        raise ValueError("pinball compares two distances row by row")
    if y.size == 0:
        return float("nan")
    gap = y - guess
    loss = np.where(gap >= 0.0, 0.5 * gap, -0.5 * gap)
    return float(np.mean(loss))


def vote(symbols: np.ndarray, target: np.ndarray, pred: np.ndarray) -> float:
    """Mean pinball inside each symbol, then the unweighted mean of those means."""

    names = np.asarray(symbols)
    y = np.asarray(target, dtype=np.float64)
    guess = np.asarray(pred, dtype=np.float64)
    if names.shape != (y.shape[0],) or y.shape != guess.shape:
        raise ValueError("each row has one symbol and two distances")
    scores = [pinball(y[names == symbol], guess[names == symbol]) for symbol in sorted(set(names.tolist()))]
    return float(np.mean(scores))


def learn_median(symbols: np.ndarray, target: np.ndarray) -> dict[int, np.ndarray]:
    """The two medians of the learning rows of one symbol."""

    names = np.asarray(symbols)
    y = np.asarray(target, dtype=np.float64)
    return {
        int(symbol): np.median(y[names == symbol], axis=0)
        for symbol in sorted(set(int(item) for item in names.tolist()))
    }


def baseline(symbols: np.ndarray, target: np.ndarray, medians: dict[int, np.ndarray]) -> np.ndarray:
    """Repeat each symbol's learning median on the rows being scored."""

    names = np.asarray(symbols)
    out = np.empty((names.shape[0], 2), dtype=np.float64)
    for row, symbol in enumerate(names.tolist()):
        if int(symbol) not in medians:
            raise KeyError(symbol)
        out[row] = medians[int(symbol)]
    if out.shape != np.asarray(target).shape:
        raise ValueError("the baseline matches the rows being scored")
    return out


def keeps(model: float, base: float) -> bool:
    """A tie does not keep. Both numbers have to be finite."""

    if not np.isfinite(model) or not np.isfinite(base):
        return False
    return bool(model < base)
