"""The window up to the close. The hour stays beside the array."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Close:
    symbol: int
    hour: int
    features: np.ndarray
    valid: np.ndarray
    close: float
    tick: float
    next_high: float
    next_low: float


def from_row(row, tick: float) -> Close:
    """Take one ingress row. `high` and `low` are the next candle. `ref` is this close."""

    features, valid = prepare(row.features, row.valid)
    if tick <= 0.0:
        raise ValueError("the tick is positive")
    hour = row.hour if row.close_hour is None else row.close_hour
    return Close(
        int(row.symbol),
        int(hour),
        features,
        valid,
        float(row.ref),
        float(tick),
        float(row.high),
        float(row.low),
    )


def prepare(features: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the closed window. Invalid steps stay invalid and are not filled."""

    values = np.asarray(features, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool)
    if values.ndim != 2:
        raise ValueError("a window is one row of closed candles")
    if mask.shape != (values.shape[0],):
        raise ValueError("the valid mask matches the window length")
    if mask.any() and not np.isfinite(values[mask]).all():
        raise ValueError("a closed candle has finite features")
    return values, mask
