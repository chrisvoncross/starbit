"""The printed part of a span on a fixed millisecond grid.

The tape is ``recv_ms`` and the price in whole ticks, in the order the map
read it. A grid point is a multiple of ``grid_ms`` on the epoch. Its price is
the last print at or before it. A quiet step carries the last price. A channel
at ``t`` is the change of that price over the channel's own width, ending at
``t``. With no print at or before ``t - width`` the value is missing. The fine
stream is the channel whose width is one grid step.

A prefix runs from the first grid point at or after the left extreme to the
decision. A longer span has more steps. Nothing is drawn onto a fixed step
count, and no print after the decision is read. ``cut`` drops the tape after
the decision before it computes anything.

Ticks are whole numbers, so a change is exact and two equal changes are a tie.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Sequence

import numpy as np
import pyarrow.parquet as pq

FINE = "fine"
SIDES = ("high", "low")
EXACT = 2**53


class PrefixError(ValueError):
    """The tape is not ordered, a price is not a tick, or the decision is not on the grid."""


@dataclass(frozen=True)
class Tape:
    """Prints as ``recv_ms`` and price in units of ``10 ** -scale``, in map order."""

    recv: np.ndarray
    ticks: np.ndarray
    scale: int

    def last(self, ms) -> np.ndarray:
        """Index of the last print at or before ``ms``. ``-1`` where there is none."""

        return np.searchsorted(self.recv, ms, side="right") - 1

    def through(self, ms: int) -> "Tape":
        """The tape with every print after ``ms`` dropped."""

        end = int(self.last(ms)) + 1
        return Tape(self.recv[:end], self.ticks[:end], self.scale)

    def tick(self, prices: Sequence[str]) -> np.ndarray:
        """Prices of the map in ticks of this tape."""

        return np.asarray(_ticks(prices, self.scale), dtype=np.int64)


@dataclass(frozen=True)
class Channels:
    """Every channel on every grid point of the tape. Row ``i`` is grid time ``(first + i) * grid_ms``.

    ``codes`` are the values of one channel as dense order codes, ``-1`` where
    missing. ``start`` is the first row of a channel that has a value. From
    there on it has one on every row.
    """

    grid_ms: int
    first: int
    names: tuple[str, ...]
    widths: tuple[int, ...]
    values: np.ndarray
    codes: np.ndarray
    start: np.ndarray

    def row(self, ms) -> np.ndarray:
        """Row of the grid point ``ms``, which must be a multiple of ``grid_ms``."""

        return np.asarray(ms) // self.grid_ms - self.first


@dataclass(frozen=True)
class Prefix:
    """One decision: the prints from the left extreme through the decision, and the grid on them."""

    fold_ms: int
    side: str
    left_ms: int
    left_tick: int
    decision_ms: int
    grid_ms: int
    recv: np.ndarray
    ticks: np.ndarray
    steps: np.ndarray
    price: np.ndarray
    names: tuple[str, ...]
    series: np.ndarray


def tape(recv: Sequence[int], prices: Sequence[str]) -> Tape:
    """Build the tape. Prices are decimal text and become whole ticks at the finest scale they use."""

    stamps = np.asarray(recv, dtype=np.int64)
    if stamps.ndim != 1 or stamps.size == 0 or stamps.size != len(prices):
        raise PrefixError("the tape needs one price per recv_ms and at least one print")
    if np.any(np.diff(stamps) < 0):
        raise PrefixError("the tape is not ordered by recv_ms")
    scale = _scale(prices)
    ticks = np.asarray(_ticks(prices, scale), dtype=np.int64)
    if np.any(ticks <= 0):
        raise PrefixError("a price on the tape is zero or negative")
    return Tape(stamps, ticks, scale)


def read(path: str | Path) -> Tape:
    """The prints of a map: ``deals.parquet`` with ``recv_ms`` and ``price``."""

    table = pq.read_table(path, columns=["recv_ms", "price"])
    return tape(table.column("recv_ms").to_numpy(), table.column("price").to_pylist())


def clock(start: int, end: int, step_ms: int) -> np.ndarray:
    """The multiples of ``step_ms`` in ``[start, end)``. No point is set relative to an extreme."""

    step = whole(step_ms, "the clock step")
    if start >= end:
        raise PrefixError(f"the range must be [a, b) with a < b, got [{start}, {end})")
    return np.arange(-(-int(start) // step), -(-int(end) // step), dtype=np.int64) * step


def whole(value: int, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise PrefixError(f"{what} must be a whole number of milliseconds, one or more, got {value!r}")
    return int(value)


def widths(grid_ms: int, channel_folds: Sequence[int]) -> tuple[int, ...]:
    """Channel widths: one grid step for the fine stream, then the folds by width."""

    return (whole(grid_ms, "grid_ms"), *sorted(whole(fold, "a channel fold") for fold in channel_folds))


def carried(band: Tape, at: np.ndarray) -> np.ndarray:
    """The price at each time: the last print at or before it. ``nan`` before the first print."""

    index = band.last(at)
    price = band.ticks[np.maximum(index, 0)].astype(np.float64)
    price[index < 0] = np.nan
    return price


def channels(band: Tape, grid_ms: int, channel_folds: Sequence[int], end_ms: int | None = None) -> Channels:
    """Every channel on the grid from the first print to the later of the last print and ``end_ms``."""

    spans = widths(grid_ms, channel_folds)
    first = int(band.recv[0]) // grid_ms
    last = int(band.recv[-1]) // grid_ms if end_ms is None else max(int(band.recv[-1]), int(end_ms)) // grid_ms
    times = np.arange(first, last + 1, dtype=np.int64) * grid_ms
    now = carried(band, times)
    values = np.empty((times.size, len(spans)), dtype=np.float64)
    codes = np.full(values.shape, -1, dtype=np.int32)
    start = np.empty(len(spans), dtype=np.int64)
    for column, width in enumerate(spans):
        values[:, column] = now - carried(band, times - width)
        finite = np.isfinite(values[:, column])
        start[column] = int(np.argmax(finite)) if finite.any() else times.size
        if not finite[start[column] :].all():
            raise PrefixError("a channel lost its value after it had one")
        codes[finite, column] = np.unique(values[finite, column], return_inverse=True)[1]
    return Channels(grid_ms, first, (FINE, *(str(width) for width in spans[1:])), spans, values, codes, start)


def cut(
    band: Tape,
    grid_ms: int,
    channel_folds: Sequence[int],
    *,
    fold_ms: int,
    side: str,
    left_ms: int,
    left_tick: int,
    decision_ms: int,
) -> Prefix:
    """The prefix of one decision. Reads the left extreme and the prints through the decision, nothing else."""

    spans = widths(grid_ms, channel_folds)
    if side not in SIDES:
        raise PrefixError(f"side must be one of {SIDES}, got {side!r}")
    if decision_ms % grid_ms:
        raise PrefixError(f"the decision {decision_ms} is not on the grid of {grid_ms} ms")
    if decision_ms < left_ms:
        raise PrefixError("the decision lies before the left extreme")
    seen = band.through(decision_ms)
    at = extreme(seen, np.asarray([left_ms]), np.asarray([left_tick]))[0]
    steps = np.arange(-(-left_ms // grid_ms), decision_ms // grid_ms + 1, dtype=np.int64) * grid_ms
    price = carried(seen, steps)
    series = np.column_stack([price - carried(seen, steps - width) for width in spans])
    return Prefix(
        fold_ms=int(fold_ms),
        side=side,
        left_ms=int(left_ms),
        left_tick=int(left_tick),
        decision_ms=int(decision_ms),
        grid_ms=spans[0],
        recv=seen.recv[at:],
        ticks=seen.ticks[at:],
        steps=steps,
        price=price,
        names=(FINE, *(str(width) for width in spans[1:])),
        series=series,
    )


def extreme(band: Tape, at_ms: np.ndarray, tick: np.ndarray) -> np.ndarray:
    """Index of the extreme print: the first print at ``at_ms`` with that price."""

    at_ms = np.asarray(at_ms, dtype=np.int64)
    tick = np.asarray(tick, dtype=np.int64)
    index = np.searchsorted(band.recv, at_ms, side="left")
    end = np.searchsorted(band.recv, at_ms, side="right")
    while True:
        inside = index < end
        miss = inside & (band.ticks[np.minimum(index, band.ticks.size - 1)] != tick)
        if not miss.any():
            break
        index = index + miss
    if np.any(index >= end):
        raise PrefixError("the map names an extreme that is not a print on the tape")
    return index


def reach(band: Tape, grid_ms: int, widest_ms: int, left_ms: np.ndarray, run_start_ms: np.ndarray) -> np.ndarray:
    """The earliest print a row reads.

    The map found the left extreme from the start of its run. The widest
    channel on the first grid point looks back ``widest_ms`` and carries the
    last print at or before that time. The earlier of the two is where the
    row begins.
    """

    left_ms = np.asarray(left_ms, dtype=np.int64)
    back = -(-left_ms // grid_ms) * grid_ms - int(widest_ms)
    index = band.last(back)
    held = np.where(index >= 0, band.recv[np.maximum(index, 0)], left_ms - int(widest_ms))
    return np.minimum(np.minimum(np.asarray(run_start_ms, dtype=np.int64), left_ms - int(widest_ms)), held)


def _scale(prices: Sequence[str]) -> int:
    return max(-_parts(text)[1] for text in set(prices))


def _ticks(prices: Sequence[str], scale: int) -> list[int]:
    known: dict[str, int] = {}
    out = []
    for text in prices:
        tick = known.get(text)
        if tick is None:
            digits, exponent = _parts(text)
            if scale + exponent < 0:
                raise PrefixError(f"the price {text!r} is not a whole tick at scale {scale}")
            tick = known[text] = digits * 10 ** (scale + exponent)
            if tick >= EXACT:
                raise PrefixError(f"the price {text!r} in ticks is past the whole numbers a float holds")
        out.append(tick)
    return out


def _parts(text: str) -> tuple[int, int]:
    """Digits and exponent of a decimal price, trailing zeros removed. No rounding context is involved."""

    try:
        value = Decimal(text)
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise PrefixError(f"a price is not decimal text: {text!r}") from exc
    if not value.is_finite() or value.is_signed():
        raise PrefixError(f"a price is not a finite positive number: {text!r}")
    _sign, digits, exponent = value.as_tuple()
    whole_digits = int("".join(str(digit) for digit in digits))
    while whole_digits and exponent < 0 and whole_digits % 10 == 0:
        whole_digits //= 10
        exponent += 1
    if exponent > 0:
        whole_digits, exponent = whole_digits * 10**exponent, 0
    return whole_digits, exponent if whole_digits else 0
