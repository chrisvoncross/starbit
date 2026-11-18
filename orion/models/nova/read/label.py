"""The two distances of the next candle, in ticks. Features are not an argument."""

from __future__ import annotations

import numpy as np


def distances(close: float, next_high: float, next_low: float, tick: float) -> np.ndarray:
    """Return `(next_high - close) / tick` and `(close - next_low) / tick`."""

    if not np.isfinite([close, next_high, next_low, tick]).all():
        raise ValueError("the next candle and the tick are finite")
    if tick <= 0.0:
        raise ValueError("the tick is positive")
    if next_high < next_low:
        raise ValueError("the next candle has high above low")
    up = (next_high - close) / tick
    down = (close - next_low) / tick
    return np.array([up, down], dtype=np.float64)
