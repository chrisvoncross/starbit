"""The first family: the columns an order fixes before it runs.

Three groups. Within the target fold: ``age_ms``, ``n_prints``, ``net_bps``,
``against_share``, ``adverse_bps``. Across the folds, for every unordered pair
of channels at lag zero: Pearson, Spearman and the share of grid points with
opposite signs. Per channel: the last grid value against the median and the
MAD of the grid values before it.

``net_bps`` lies in the run direction: after a high the decline since the
high, after a low the rise since the low. The side is not a sign in the
column. Missing stays missing: a value this module cannot stand behind is
``nan``, and a rule that asks for it does not fire.

Pearson and Spearman are ``scipy.stats.pearsonr`` and ``spearmanr``. Only
``.statistic`` is read. The p-value assumes independent points, and
overlapping changes on one grid are not that. Nothing is fitted here.

``row`` is the contract, one decision at a time. ``block`` computes the same
numbers for many rows.
"""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
from scipy import stats

from polaris.prefix.grid import FINE, Prefix

FAMILY = "first"
WITHIN = ("age_ms", "n_prints", "net_bps", "against_share", "adverse_bps")
STATS = ("pearson", "spearman", "against")
LEVEL = "robust_z"
MAD_SCALE = 1.4826
BPS = 10_000.0
MIN_POINTS = 3


class FamilyError(ValueError):
    """The lists do not name a family, or a prefix is not one this family can read."""


def folds(values: Sequence[int], what: str) -> tuple[int, ...]:
    """A fold list as given: whole milliseconds, one or more, each named once."""

    out = tuple(values)
    if not out or any(isinstance(fold, bool) or not isinstance(fold, int) or fold < 1 for fold in out):
        raise FamilyError(f"{what} must be whole milliseconds, one or more, got {list(values)!r}")
    if len(set(out)) != len(out):
        raise FamilyError(f"{what} names a fold twice: {list(values)!r}")
    return out


def channels(channel_folds: Sequence[int]) -> tuple[str, ...]:
    """Channel names: the fine stream, then the folds by width."""

    return (FINE, *(str(fold) for fold in sorted(folds(channel_folds, "channel_folds"))))


def pairs(count: int) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs ``a < b`` over ``count`` channels, so a pair has one name."""

    return np.triu_indices(count, 1)


def names(target_folds: Sequence[int], channel_folds: Sequence[int]) -> tuple[str, ...]:
    """Every column of the family, in the order the frame holds them."""

    targets = folds(target_folds, "target_folds")
    series = channels(channel_folds)
    out = [f"within:{fold}:{name}" for fold in targets for name in WITHIN]
    first, second = pairs(len(series))
    out.extend(f"pair:{series[a]}:{series[b]}:{stat}" for a, b in zip(first, second) for stat in STATS)
    out.extend(f"level:{name}:{LEVEL}" for name in series)
    return tuple(out)


def count(targets: int, channel_folds: int) -> int:
    """``5z + 3 k(k+1)/2 + (k+1)`` columns for ``z`` target folds and ``k`` channel folds."""

    return len(WITHIN) * targets + len(STATS) * channel_folds * (channel_folds + 1) // 2 + channel_folds + 1


def candidates(columns: int, quantiles: int) -> int:
    """Two rules per column and quantile."""

    return columns * quantiles * 2


def points(min_points: int) -> int:
    if isinstance(min_points, bool) or not isinstance(min_points, int) or min_points < MIN_POINTS:
        raise FamilyError(f"min_points must be a whole number, {MIN_POINTS} or more, got {min_points!r}")
    return min_points


def within(prefix: Prefix) -> dict[str, float]:
    """The five columns of the target fold, from the left extreme through the decision."""

    direction = -1 if prefix.side == "high" else 1
    ticks = prefix.ticks.astype(np.float64)
    left = float(prefix.left_tick)
    steps = np.diff(prefix.price)
    signed = steps[steps != 0]
    if prefix.side == "high":
        adverse = float((ticks - np.minimum.accumulate(ticks)).max())
    else:
        adverse = float((np.maximum.accumulate(ticks) - ticks).max())
    return {
        "age_ms": float(prefix.decision_ms - prefix.left_ms),
        "n_prints": float(ticks.size),
        "net_bps": direction * (float(ticks[-1]) - left) / left * BPS,
        "against_share": float(np.mean(np.sign(signed) == -direction)) if signed.size else float("nan"),
        "adverse_bps": adverse / left * BPS,
    }


def pair(x: np.ndarray, y: np.ndarray, min_points: int) -> tuple[float, float, float]:
    """Pearson, Spearman and the share of opposite signs of two channels at lag zero.

    Points where either channel is not finite are removed before the call.
    Fewer than ``min_points`` left is no value. A constant channel is no value.
    """

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    nan = float("nan")
    if x.size < points(min_points):
        return nan, nan, nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pearson = float(stats.pearsonr(x, y).statistic)
        spearman = float(stats.spearmanr(x, y).statistic)
    both = (x != 0) & (y != 0)
    against = float(np.mean(np.sign(x[both]) != np.sign(y[both]))) if both.any() else nan
    return pearson, spearman, against


def robust_z(series: np.ndarray, min_points: int) -> float:
    """The last value against the median and MAD of the values before it.

    The last value is not in the median or the MAD. A zero MAD is missing, not
    infinite. Fewer than ``min_points`` finite values before it is missing.
    """

    series = np.asarray(series, dtype=np.float64)
    if series.size == 0 or not np.isfinite(series[-1]):
        return float("nan")
    before = series[:-1]
    before = before[np.isfinite(before)]
    if before.size < points(min_points):
        return float("nan")
    median = np.median(before)
    mad = np.median(np.abs(before - median))
    if mad == 0:
        return float("nan")
    return float((series[-1] - median) / (MAD_SCALE * mad))


def row(prefix: Prefix, min_points: int) -> dict[str, float]:
    """The columns one decision can have a value in. Keys are the names of ``names``."""

    out = {f"within:{prefix.fold_ms}:{name}": value for name, value in within(prefix).items()}
    series = prefix.names
    first, second = pairs(len(series))
    for a, b in zip(first, second):
        values = pair(prefix.series[:, a], prefix.series[:, b], min_points)
        for stat, value in zip(STATS, values):
            out[f"pair:{series[a]}:{series[b]}:{stat}"] = value
    for index, name in enumerate(series):
        out[f"level:{name}:{LEVEL}"] = robust_z(prefix.series[:, index], min_points)
    return out
