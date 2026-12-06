"""The family for many rows at once. Same numbers as ``columns.row``.

A row is a slice of the channel grid: from the first grid point at or after
the left extreme to the decision. The slice is read in place. Its length is
the length of the span so far, and no slice is stretched.

Calling scipy once per pair and row does not finish on 4095 pairs. The sums
are taken for all pairs of a slice together instead. Channel values are whole
ticks, and ranks are taken as whole numbers, so every sum of products is
exact. A column therefore has the same value whether it is computed alone or
with the whole family, and the read can compute the one column it needs.
The tests hold each number against ``pearsonr`` and ``spearmanr``.

Missing stays missing. Fewer than ``min_points`` joint points, a constant
channel, a zero MAD, no signed step: ``nan``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from polaris.family.columns import (
    BPS,
    LEVEL,
    MAD_SCALE,
    STATS,
    WITHIN,
    FamilyError,
    channels,
    folds,
    names,
    pairs,
    points,
)
from polaris.prefix.grid import Channels, Tape
from polaris.prefix.grid import channels as grid_channels
from polaris.span.rows import Seen

EXACT = float(2**53)


@dataclass(frozen=True)
class Engine:
    """A tape, its channel grid and the lists of one order."""

    band: Tape
    grid: Channels
    targets: tuple[int, ...]
    min_points: int
    names: tuple[str, ...]
    first: np.ndarray
    second: np.ndarray
    up: np.ndarray
    down: np.ndarray


def engine(
    band: Tape,
    target_folds: Sequence[int],
    channel_folds: Sequence[int],
    grid_ms: int,
    min_points: int,
    end_ms: int | None = None,
) -> Engine:
    """Build the channel grid once. ``end_ms`` is the last decision the engine will be asked for."""

    targets = folds(target_folds, "target_folds")
    series = channels(channel_folds)
    grid = grid_channels(band, grid_ms, channel_folds, end_ms)
    if grid.names != series:
        raise FamilyError("the grid and the family disagree on the channel names")
    fine = grid.values[:, 0]
    first, second = pairs(len(series))
    return Engine(
        band=band,
        grid=grid,
        targets=targets,
        min_points=points(min_points),
        names=names(targets, channel_folds),
        first=first,
        second=second,
        up=np.cumsum(fine > 0),
        down=np.cumsum(fine < 0),
    )


def frame(tool: Engine, seen: Seen, pick=None) -> np.ndarray:
    """The family for these rows, as ``rows x columns``. ``nan`` is missing.

    ``pick`` names positions in ``tool.names``, ascending. Only what those
    columns need is computed, and each has the number it has in the whole frame.
    """

    lo, hi = _slices(tool, seen)
    pick = _picked(tool, pick)
    base = len(WITHIN) * len(tool.targets)
    level = base + len(STATS) * tool.first.size
    out = np.full((len(seen), pick.size), np.nan)
    inner = np.flatnonzero(pick < base)
    if inner.size:
        found = _within(tool, seen, lo, hi)
        whole = np.full((len(seen), base), np.nan)
        for index, fold in enumerate(tool.targets):
            mine = seen.fold_ms == fold
            whole[mine, len(WITHIN) * index : len(WITHIN) * (index + 1)] = found[mine]
        out[:, inner] = whole[:, pick[inner]]
    spots = {}
    for offset, stat in enumerate(STATS):
        at = np.flatnonzero((pick >= base) & (pick < level) & ((pick - base) % len(STATS) == offset))
        if at.size:
            pair = (pick[at] - base) // len(STATS)
            spots[stat] = (at, tool.first[pair], tool.second[pair])
    last = np.flatnonzero(pick >= level)
    want = (*spots, *((LEVEL,) if last.size else ()))
    if not want:
        return out
    for row in range(len(seen)):
        found = _cross(tool, int(lo[row]), int(hi[row]), None, want)
        for stat, (at, first, second) in spots.items():
            out[row, at] = found[stat][first, second]
        if last.size:
            out[row, last] = found[LEVEL][pick[last] - level]
    return out


def units(tool: Engine) -> tuple[np.ndarray, ...]:
    """Column positions that one pass over the rows gives together.

    The within and level columns, then each pair statistic. A pass that cannot
    hold the whole frame computes one of these, or a piece of one, at a time.
    """

    base = len(WITHIN) * len(tool.targets)
    level = base + len(STATS) * tool.first.size
    light = np.concatenate((np.arange(base), np.arange(level, len(tool.names))))
    heavy = tuple(np.arange(base + offset, level, len(STATS)) for offset in range(len(STATS)))
    return tuple(unit for unit in (light, *heavy) if unit.size)


def column(tool: Engine, name: str, seen: Seen) -> np.ndarray:
    """One column of the family for these rows. The same numbers ``frame`` gives for it."""

    if name not in tool.names:
        raise FamilyError(f"{name!r} is not a column of this family")
    lo, hi = _slices(tool, seen)
    kind, *rest = name.split(":")
    out = np.full(len(seen), np.nan)
    if kind == "within":
        mine = seen.fold_ms == int(rest[0])
        out[mine] = _within(tool, seen, lo, hi)[mine, WITHIN.index(rest[1])]
        return out
    series = tool.grid.names
    if kind == "pair":
        cols = np.asarray([series.index(rest[0]), series.index(rest[1])])
        for at in range(len(seen)):
            out[at] = _cross(tool, int(lo[at]), int(hi[at]), cols, (rest[2],))[rest[2]][0, 1]
        return out
    cols = np.asarray([series.index(rest[0])])
    for at in range(len(seen)):
        out[at] = _cross(tool, int(lo[at]), int(hi[at]), cols, (LEVEL,))[LEVEL][0]
    return out


def steps(tool: Engine, seen: Seen) -> np.ndarray:
    """Grid points in the prefix of each row. No label is read."""

    lo, hi = _slices(tool, seen)
    return hi - lo + 1


def _picked(tool: Engine, pick) -> np.ndarray:
    total = len(tool.names)
    if pick is None:
        return np.arange(total)
    pick = np.asarray(pick, dtype=np.int64).reshape(-1)
    if pick.size and (pick[0] < 0 or pick[-1] >= total or np.any(np.diff(pick) <= 0)):
        raise FamilyError("picked columns must be positions in the family, ascending, each once")
    return pick


def _slices(tool: Engine, seen: Seen) -> tuple[np.ndarray, np.ndarray]:
    grid = tool.grid
    if np.any(seen.decision_ms % grid.grid_ms):
        raise FamilyError(f"a decision is not on the grid of {grid.grid_ms} ms")
    lo = -(-seen.left_ms // grid.grid_ms) - grid.first
    hi = seen.decision_ms // grid.grid_ms - grid.first
    if len(seen) and (lo.min() < 0 or hi.max() >= grid.values.shape[0] or np.any(hi < lo)):
        raise FamilyError("a row lies outside the grid the engine was built for")
    return lo, hi


def _within(tool: Engine, seen: Seen, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    band = tool.band
    last = band.last(seen.decision_ms)
    if np.any(last < seen.left_at):
        raise FamilyError("a decision lies before its left extreme")
    left = seen.left_tick.astype(np.float64)
    ups = tool.up[hi] - tool.up[lo]
    downs = tool.down[hi] - tool.down[lo]
    signed = ups + downs
    against = np.where(seen.direction < 0, ups, downs)
    out = np.empty((len(seen), len(WITHIN)))
    out[:, 0] = seen.decision_ms - seen.left_ms
    out[:, 1] = last - seen.left_at + 1
    out[:, 2] = seen.direction * (band.ticks[last].astype(np.float64) - left) / left * BPS
    with np.errstate(invalid="ignore", divide="ignore"):
        out[:, 3] = np.where(signed > 0, against / signed, np.nan)
    out[:, 4] = _adverse(band, seen, last) / left * BPS
    return out


def _adverse(band: Tape, seen: Seen, last: np.ndarray) -> np.ndarray:
    """Largest move against the run among the prints of each prefix, in ticks."""

    out = np.empty(len(seen))
    if not len(seen):
        return out
    change = np.flatnonzero((np.diff(seen.left_at) != 0) | (np.diff(seen.fold_ms) != 0)) + 1
    begins = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(seen)]))
    for a, b in zip(begins.tolist(), ends.tolist()):
        at = int(seen.left_at[a])
        ticks = band.ticks[at : int(last[a:b].max()) + 1]
        if seen.direction[a] < 0:
            worst = np.maximum.accumulate(ticks - np.minimum.accumulate(ticks))
        else:
            worst = np.maximum.accumulate(np.maximum.accumulate(ticks) - ticks)
        out[a:b] = worst[last[a:b] - at]
    return out


def _cross(tool: Engine, lo: int, hi: int, cols: np.ndarray | None, want: Sequence[str]) -> dict[str, np.ndarray]:
    """Pair statistics as ``m x m`` and the level as ``m`` on grid rows ``lo..hi``.

    A channel has no value before its ``start``. A pair is taken on the rows
    where both have one, a level on the rows where its channel has one.
    """

    begin = tool.grid.start if cols is None else tool.grid.start[cols]
    size = begin.size
    stats = [name for name in want if name != LEVEL]
    if np.all(begin <= lo):
        out = _pairs(tool, lo, hi, cols, stats, size)
        if LEVEL in want:
            out[LEVEL] = _level(tool, lo, hi, cols, size)
        return out
    begin = np.maximum(begin, lo)
    out = {name: np.full((size, size), np.nan) for name in stats}
    if LEVEL in want:
        out[LEVEL] = np.full(size, np.nan)
    for edge in np.unique(begin).tolist():
        if edge > hi:
            continue
        members = np.flatnonzero(begin <= edge)
        chosen = members if cols is None else cols[members]
        found = _pairs(tool, edge, hi, chosen, stats, members.size)
        fresh = np.maximum.outer(begin[members], begin[members]) == edge
        for name in stats:
            block = out[name][np.ix_(members, members)]
            block[fresh] = found[name][fresh]
            out[name][np.ix_(members, members)] = block
        if LEVEL in want:
            own = np.flatnonzero(begin == edge)
            out[LEVEL][own] = _level(tool, edge, hi, own if cols is None else cols[own], own.size)
    return out


def _pairs(tool: Engine, lo: int, hi: int, cols: np.ndarray | None, stats: Sequence[str], size: int) -> dict[str, np.ndarray]:
    count = hi - lo + 1
    if count < tool.min_points or not stats:
        return {name: np.full((size, size), np.nan) for name in stats}
    values = tool.grid.values[lo : hi + 1] if cols is None else tool.grid.values[lo : hi + 1, cols]
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        if "pearson" in stats:
            out["pearson"] = _pearson(values, count)
        if "spearman" in stats:
            codes = tool.grid.codes[lo : hi + 1] if cols is None else tool.grid.codes[lo : hi + 1, cols]
            out["spearman"] = _spearman(codes, count)
        if "against" in stats:
            sign = np.sign(values)
            mark = np.abs(sign)
            both = mark.T @ mark
            out["against"] = (both - sign.T @ sign) / (2 * both)
    return out


def _pearson(values: np.ndarray, count: int) -> np.ndarray:
    low = values.min(axis=0)
    if float((values.max(axis=0) - low).max()) ** 2 * count >= EXACT:
        raise FamilyError("a prefix is too long or too wide for exact sums of products")
    moved = values - low
    total = moved.sum(axis=0)
    cross = count * (moved.T @ moved) - np.outer(total, total)
    spread = np.sqrt(cross.diagonal())
    return np.clip(cross / np.outer(spread, spread), -1.0, 1.0)


def _spearman(codes: np.ndarray, count: int) -> np.ndarray:
    """Pearson on average ranks. Ranks come from counts of the order codes, ties share a rank."""

    if float(count) ** 3 >= EXACT:
        raise FamilyError("a prefix is too long for exact sums of rank products")
    low = codes.min(axis=0).astype(np.int64)
    width = codes.max(axis=0) - low + 1
    offset = np.concatenate(([0], np.cumsum(width)[:-1]))
    keys = codes - (low - offset)
    tally = np.bincount(keys.ravel(), minlength=int(width.sum()))
    below = np.cumsum(tally) - tally - np.repeat(np.arange(width.size) * count, width)
    centred = (2 * below + tally - count).astype(np.float64)[keys]
    cross = centred.T @ centred
    spread = np.sqrt(cross.diagonal())
    return np.clip(cross / np.outer(spread, spread), -1.0, 1.0)


def _level(tool: Engine, lo: int, hi: int, cols: np.ndarray | None, size: int) -> np.ndarray:
    """The value on row ``hi`` against median and MAD of rows ``lo..hi-1``."""

    count = hi - lo
    if count < tool.min_points:
        return np.full(size, np.nan)
    values = tool.grid.values[lo : hi + 1] if cols is None else tool.grid.values[lo : hi + 1, cols]
    before = np.ascontiguousarray(values[:-1].T)
    median = _middle(before, count)
    mad = _middle(np.abs(before - median[:, None]), count)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(mad > 0, (values[-1] - median) / (MAD_SCALE * mad), np.nan)


def _middle(block: np.ndarray, count: int) -> np.ndarray:
    """Median along the rows of ``block``. The block is reordered in place."""

    half = count // 2
    block.partition(half, axis=1)
    upper = block[:, half]
    if count % 2:
        return upper.copy()
    return (block[:, :half].max(axis=1) + upper) / 2
