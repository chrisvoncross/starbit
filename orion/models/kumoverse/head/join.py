"""The first head. The two medians are Tabular's. The other three sit on the row."""

from __future__ import annotations

import numpy as np


def pinball(y: np.ndarray, guess: np.ndarray, tau: float = 0.5) -> np.ndarray:
    error = np.asarray(y, dtype=np.float64) - np.asarray(guess, dtype=np.float64)
    return np.where(error >= 0.0, tau * error, (tau - 1.0) * error)


def medians(tabular_high: np.ndarray, tabular_low: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(tabular_high, dtype=np.float64), np.asarray(tabular_low, dtype=np.float64)
