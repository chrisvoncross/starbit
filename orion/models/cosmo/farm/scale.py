"""Champion level. The last five minutes set loc and scale. The raw stays beside.

A quiet window hears 0. The floor is 1e-5 times max(|loc|, 1), at least 1e-5.
The band is ten orders against the spread of every print up to the stamp.
The net hears float32. The reverse takes the float64 look, sinh, times scale, plus loc.
"""

from __future__ import annotations

from bisect import bisect_left

import numpy as np

from orion.models.cosmo.config import KAPPA, LOOKBACK_MS, REL


def unique(raw: np.ndarray) -> np.ndarray:
    """One copy of each value. A repeated stamp does not own a count unit."""
    values = np.asarray(raw, dtype=np.float64)
    if values.size == 0:
        return values
    ordered = np.sort(values)
    keep = np.concatenate([[True], np.diff(ordered) > 0.0])
    return ordered[keep]


def fit(stamps: np.ndarray, values: np.ndarray, past: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heard look, loc, and scale for every print. Later prints do not rewrite earlier ones."""
    stamps = np.asarray(stamps, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty
    loc, std = _window(stamps, values)
    scale = _floor(stamps, values, loc, std, past)
    heard = np.arcsinh((values - loc) / scale)
    quiet = scale <= 0.0
    heard = np.where(quiet, 0.0, heard)
    return heard, loc, scale


def fit_last(stamps: np.ndarray, values: np.ndarray, past: dict | None = None) -> tuple[float, float, float]:
    """Heard look, loc, and scale of the last print. Same equation as ``fit``."""
    stamps = np.asarray(stamps, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        raise ValueError("fit_last needs a print")
    loc, std = _window_last(stamps, values)
    scale = _floor_last(values, loc, std, past)
    if scale <= 0.0:
        return 0.0, loc, scale
    heard = float(np.arcsinh((float(values[-1]) - loc) / scale))
    return heard, loc, scale


def _finish(
    last: float,
    loc: float,
    std: float,
    floor_n: int,
    floor_sum: float,
    floor_sq: float,
    past: dict | None = None,
) -> tuple[float, float, float]:
    held = 0 if not past else int(past["n"])
    total = 0.0 if not past else float(past["sum"])
    square = 0.0 if not past else float(past["sq"])
    floor_count = held + int(floor_n)
    floor_mean = (total + float(floor_sum)) / floor_count
    floor_var = max((square + float(floor_sq)) / floor_count - floor_mean * floor_mean, 0.0)
    wide = float(np.sqrt(floor_var))
    floor = max(REL * max(abs(loc), 1.0), REL)
    lo = max(floor, wide * 10.0 ** (-KAPPA))
    hi = max(lo, max(wide, floor) * 10.0 ** KAPPA)
    base = std if std > 0.0 else lo
    scale = min(max(base, lo), hi)
    if scale <= 0.0:
        return 0.0, loc, scale
    heard = float(np.arcsinh((float(last) - loc) / scale))
    return heard, loc, scale


def _span_sums(prefix: list[float], prefix_sq: list[float], start: int, end: int, shift: float) -> tuple[float, float]:
    raw = float(prefix[end]) - float(prefix[start])
    raw_sq = float(prefix_sq[end]) - float(prefix_sq[start])
    count = end - start
    return raw - count * shift, raw_sq - 2.0 * shift * raw + count * shift * shift


class Hear:
    """Running window and floor of one series. ``push`` is the one last hearing."""

    def __init__(self) -> None:
        self.t: list[int] = []
        self.v: list[float] = []
        self.origin = 0.0
        self.sum = [0.0]
        self.sq = [0.0]
        self.fprefix = [0.0]
        self.fsqprefix = [0.0]
        self.floor_origin = 0.0

    def push(self, stamp: int, value: float, past: dict | None = None) -> float:
        value = float(value)
        if not self.v:
            self.origin = value
            self.floor_origin = float(past["origin"]) if past and past["n"] else value
        self.t.append(int(stamp))
        self.v.append(value)
        win_delta = value - self.origin
        self.sum.append(self.sum[-1] + win_delta)
        self.sq.append(self.sq[-1] + win_delta * win_delta)
        floor_delta = value - self.floor_origin
        self.fprefix.append(self.fprefix[-1] + floor_delta)
        self.fsqprefix.append(self.fsqprefix[-1] + floor_delta * floor_delta)
        heard, _loc, _scale = self.fit_last_span(0, len(self.v), past)
        return float(heard)

    def fit_last_span(self, start: int, end: int, past: dict | None = None) -> tuple[float, float, float]:
        """The same last hearing as ``fit_last`` on ``v[start:end]``."""
        if end <= start or end > len(self.v) or start < 0:
            raise ValueError("fit_last needs a print")
        origin = float(self.v[start])
        left = bisect_left(self.t, int(self.t[end - 1]) - LOOKBACK_MS, lo=start, hi=end)
        count = end - left
        win_sum, win_sq = _span_sums(self.sum, self.sq, left, end, origin - float(self.origin))
        mean = win_sum / count
        var = win_sq / count - mean * mean
        loc = mean + origin
        std = float(np.sqrt(max(var, 0.0)))
        floor_origin = float(past["origin"]) if past and past["n"] else origin
        floor_sum, floor_sq = _span_sums(self.fprefix, self.fsqprefix, start, end, floor_origin - float(self.floor_origin))
        return _finish(float(self.v[end - 1]), loc, std, end - start, floor_sum, floor_sq, past)


def hear(raw: float, loc: float, scale: float) -> float:
    if scale == 0.0:
        return 0.0
    return float(np.arcsinh((float(raw) - float(loc)) / float(scale)))


def restore(heard: float, loc: float, scale: float) -> float:
    """Raw from the float64 look."""
    return float(np.sinh(float(heard)) * float(scale) + float(loc))


def _sums(values: np.ndarray, origin: float) -> tuple[np.ndarray, np.ndarray]:
    shifted = values - origin
    total = values.size
    csum = np.empty(total + 1, dtype=np.float64)
    csq = np.empty(total + 1, dtype=np.float64)
    csum[0] = 0.0
    csq[0] = 0.0
    csum[1:] = np.cumsum(shifted)
    csq[1:] = np.cumsum(shifted * shifted)
    return csum, csq


def _window(stamps: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    origin = float(values[0])
    csum, csq = _sums(values, origin)
    total = values.size
    left = np.searchsorted(stamps, stamps - LOOKBACK_MS, side="left")
    index = np.arange(total)
    count = index - left + 1
    mean = (csum[index + 1] - csum[left]) / count
    var = (csq[index + 1] - csq[left]) / count - mean * mean
    std = np.sqrt(np.maximum(var, 0.0))
    loc = mean + origin
    return loc, std


def _window_last(stamps: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    origin = float(values[0])
    csum, csq = _sums(values, origin)
    left = int(np.searchsorted(stamps, stamps[-1] - LOOKBACK_MS, side="left"))
    count = values.size - left
    mean = (csum[-1] - csum[left]) / count
    var = (csq[-1] - csq[left]) / count - mean * mean
    std = float(np.sqrt(max(var, 0.0)))
    return mean + origin, std


def _floor(stamps: np.ndarray, values: np.ndarray, loc: np.ndarray, std: np.ndarray, past: dict | None = None) -> np.ndarray:
    origin = float(past["origin"]) if past and past["n"] else float(values[0])
    csum, csq = _sums(values, origin)
    total = values.size
    index = np.arange(total)
    held = 0.0 if not past else float(past["n"])
    count = held + index + 1
    mean = ((0.0 if not past else float(past["sum"])) + csum[1:]) / count
    var = np.maximum(((0.0 if not past else float(past["sq"])) + csq[1:]) / count - mean * mean, 0.0)
    wide = np.sqrt(var)
    floor = REL * np.maximum(np.abs(loc), 1.0)
    floor = np.maximum(floor, REL)
    lo = np.maximum(floor, wide * 10.0 ** (-KAPPA))
    hi = np.maximum(lo, np.maximum(wide, floor) * 10.0 ** KAPPA)
    base = np.where(std > 0.0, std, lo)
    return np.minimum(np.maximum(base, lo), hi)


def _floor_last(values: np.ndarray, loc: float, std: float, past: dict | None = None) -> float:
    origin = float(past["origin"]) if past and past["n"] else float(values[0])
    csum, csq = _sums(values, origin)
    held = 0.0 if not past else float(past["n"])
    count = held + values.size
    mean = ((0.0 if not past else float(past["sum"])) + csum[-1]) / count
    var = max(((0.0 if not past else float(past["sq"])) + csq[-1]) / count - mean * mean, 0.0)
    wide = float(np.sqrt(var))
    floor = max(REL * max(abs(loc), 1.0), REL)
    lo = max(floor, wide * 10.0 ** (-KAPPA))
    hi = max(lo, max(wide, floor) * 10.0 ** KAPPA)
    base = std if std > 0.0 else lo
    return min(max(base, lo), hi)
