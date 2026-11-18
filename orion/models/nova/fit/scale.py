"""Ticks, log1p, then median and MAD on the last S closed candles of this window."""

from __future__ import annotations

import numpy as np

KINDS = ("price", "count", "ratio")


def scale_window(
    features: np.ndarray,
    valid: np.ndarray,
    close: float,
    tick: float,
    kinds: tuple[str, ...],
    span: int,
) -> tuple[np.ndarray, float]:
    """Scale one window by itself. The returned scale is the number the head sees."""

    if span < 1:
        raise ValueError("S is at least one closed candle")
    if tick <= 0.0 or not np.isfinite(tick) or not np.isfinite(close):
        raise ValueError("close and tick are finite and the tick is positive")
    values = np.array(features, dtype=np.float64, copy=True)
    mask = np.asarray(valid, dtype=bool)
    if values.ndim != 2 or mask.shape != (values.shape[0],):
        raise ValueError("scale sees one window")
    if len(kinds) != values.shape[1] or any(kind not in KINDS for kind in kinds):
        raise ValueError("each channel is price, count, or ratio")
    if mask.any() and not np.isfinite(values[mask]).all():
        raise ValueError("a closed candle has finite features")

    for index, kind in enumerate(kinds):
        if kind == "price":
            values[:, index] = (values[:, index] - close) / tick
        elif kind == "count":
            if mask.any() and np.any(values[mask, index] < 0.0):
                raise ValueError("a count is not negative")
            values[:, index] = np.log1p(values[:, index])

    unit = _scale(values, mask, kinds, span)
    for index, kind in enumerate(kinds):
        if kind == "price":
            values[:, index] = values[:, index] / unit
    values[~mask] = 0.0
    return values, unit


def _scale(values: np.ndarray, mask: np.ndarray, kinds: tuple[str, ...], span: int) -> float:
    price = next((index for index, kind in enumerate(kinds) if kind == "price"), None)
    if price is None:
        return 1.0
    changes = _changes(values[:, price], mask, span)
    if changes.size == 0:
        return 1.0
    center = float(np.median(changes))
    mad = float(np.median(np.abs(changes - center)))
    if mad == 0.0:
        return 1.0
    return mad


def _changes(levels: np.ndarray, mask: np.ndarray, span: int) -> np.ndarray:
    """Tick changes inside the last S valid candles. A gap adds no change."""

    chosen = np.flatnonzero(mask)[-span:]
    inside = set(int(index) for index in chosen)
    changes = [
        float(levels[index] - levels[index - 1])
        for index in chosen
        if int(index) - 1 in inside
    ]
    return np.asarray(changes, dtype=np.float64)
