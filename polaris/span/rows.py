"""A decision on a forward span, taken while the right extreme is not yet confirmed.

A span is two consecutive extremes of one fold, in run order. The sides
alternate. An extreme is confirmed when the bucket ``recv_ms // fold_ms``
closes whose close shows the counter step. That time is ``known_ms``: the
close of the bucket of the first print after ``run_end_ms``. Before it only
the map knows that the print was an extreme.

The decision clock is a fixed grid on the epoch. Every clock point in
``[known_ms left, known_ms right)`` is one row of the span. No row is set
relative to an extreme and no row is dropped for its label. The remaining
time is ``right_ms - decision_ms``. Inside ``[lead_ms, horizon_ms]`` the row is
positive. Above it the path goes on. Below it the order would be late, also
when the right extreme has printed and is not yet confirmed. Both are
negative rows.

``Seen`` is what a column may read: the decision and the left extreme. The
remaining time is the target and is not in it.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Sequence

import numpy as np
import pyarrow.parquet as pq

from polaris.early.gate import early, lead
from polaris.prefix.grid import SIDES, Tape, extreme

MAP_COLUMNS = ("fold_ms", "extreme_ms", "price", "side", "run_start_ms", "run_end_ms")


class SpanError(ValueError):
    """The map is not in run order, the horizon does not outlast the lead, or the decision is no row of the span."""


@dataclass(frozen=True)
class Span:
    """Left and right extreme of one fold. ``side`` is the side of the left extreme."""

    fold_ms: int
    side: str
    left_ms: int
    left_tick: int
    known_ms: int
    run_start_ms: int
    right_ms: int
    right_known_ms: int


@dataclass(frozen=True)
class Decision:
    """One row: a clock point on a span and its label."""

    span: Span
    decision_ms: int
    positive: bool


@dataclass(frozen=True)
class Extrema:
    """The extrema table of a map, in file order."""

    fold_ms: np.ndarray
    extreme_ms: np.ndarray
    price: np.ndarray
    high: np.ndarray
    run_start_ms: np.ndarray
    run_end_ms: np.ndarray


@dataclass(frozen=True)
class Turns:
    """The extremes of one fold in run order. ``at`` is the print index of the extreme on the tape."""

    fold_ms: int
    extreme_ms: np.ndarray
    tick: np.ndarray
    high: np.ndarray
    run_start_ms: np.ndarray
    known_ms: np.ndarray
    at: np.ndarray

    def span(self, left: int) -> Span:
        """The span from extreme ``left`` to its successor."""

        if not 0 <= left < self.known_ms.size - 1:
            raise SpanError(f"fold {self.fold_ms} has no span starting at extreme {left}")
        return Span(
            fold_ms=self.fold_ms,
            side=SIDES[0] if self.high[left] else SIDES[1],
            left_ms=int(self.extreme_ms[left]),
            left_tick=int(self.tick[left]),
            known_ms=int(self.known_ms[left]),
            run_start_ms=int(self.run_start_ms[left]),
            right_ms=int(self.extreme_ms[left + 1]),
            right_known_ms=int(self.known_ms[left + 1]),
        )


@dataclass(frozen=True)
class Seen:
    """What a column may read of each row. ``direction`` is -1 after a high and +1 after a low."""

    fold_ms: np.ndarray
    decision_ms: np.ndarray
    left_ms: np.ndarray
    left_tick: np.ndarray
    left_at: np.ndarray
    direction: np.ndarray

    def __len__(self) -> int:
        return int(self.decision_ms.size)

    def take(self, index) -> "Seen":
        return Seen(*(getattr(self, field.name)[index] for field in fields(self)))


@dataclass(frozen=True)
class Rows:
    """Rows on the clock. ``turn`` names the right extreme. ``hi`` is its ``known_ms``."""

    seen: Seen
    turn: np.ndarray
    run_start_ms: np.ndarray
    hi: np.ndarray
    right_ms: np.ndarray

    def __len__(self) -> int:
        return len(self.seen)

    def take(self, index) -> "Rows":
        return Rows(self.seen.take(index), self.turn[index], self.run_start_ms[index], self.hi[index], self.right_ms[index])


def decide(span: Span, decision_ms: int, lead_ms: int, horizon_ms: int) -> Decision:
    """The row of ``decision_ms`` on ``span``. A late decision is a negative row, not an error."""

    window(lead_ms, horizon_ms)
    if not span.known_ms <= decision_ms < span.right_known_ms:
        raise SpanError(
            f"the decision {decision_ms} is no row of this span: "
            f"its rows lie in [{span.known_ms}, {span.right_known_ms})"
        )
    remain_ms = span.right_ms - decision_ms
    return Decision(span, int(decision_ms), bool(early(remain_ms, lead_ms)) and remain_ms <= horizon_ms)


def window(lead_ms: int, horizon_ms: int) -> tuple[int, int]:
    """Lead and horizon as an order may state them: the horizon is longer than the lead."""

    lead(lead_ms)
    if isinstance(horizon_ms, bool) or not isinstance(horizon_ms, (int, np.integer)) or horizon_ms <= lead_ms:
        raise SpanError(f"horizon_ms must be a whole number above lead_ms={lead_ms}, got {horizon_ms!r}")
    return int(lead_ms), int(horizon_ms)


def known(recv: np.ndarray, fold_ms: int, run_end_ms: np.ndarray) -> np.ndarray:
    """``(t1 // fold_ms + 1) * fold_ms`` with ``t1`` the first print after ``run_end_ms``."""

    after = np.searchsorted(recv, run_end_ms, side="right")
    if np.any(after >= recv.size):
        raise SpanError(f"fold {fold_ms}: a run has no print after it, so the map cannot have confirmed it")
    return (recv[after] // fold_ms + 1) * fold_ms


def load(path: str | Path) -> Extrema:
    """The extrema of a map: ``extrema.parquet``, rows kept in file order."""

    table = pq.read_table(path, columns=list(MAP_COLUMNS))
    side = np.asarray(table.column("side").to_pylist(), dtype=object)
    high = side == SIDES[0]
    if not np.all(high | (side == SIDES[1])):
        raise SpanError(f"side must be one of {SIDES}")
    return Extrema(
        fold_ms=table.column("fold_ms").to_numpy().astype(np.int64),
        extreme_ms=table.column("extreme_ms").to_numpy().astype(np.int64),
        price=np.asarray(table.column("price").to_pylist(), dtype=object),
        high=high,
        run_start_ms=table.column("run_start_ms").to_numpy().astype(np.int64),
        run_end_ms=table.column("run_end_ms").to_numpy().astype(np.int64),
    )


def turns(band: Tape, extrema: Extrema, fold_ms: int) -> Turns:
    """The extremes of ``fold_ms`` with ``known_ms`` and their place on the tape."""

    mine = np.flatnonzero(extrema.fold_ms == fold_ms)
    if mine.size == 0:
        raise SpanError(f"the map has no fold {fold_ms}")
    extreme_ms = extrema.extreme_ms[mine]
    run_start_ms = extrema.run_start_ms[mine]
    run_end_ms = extrema.run_end_ms[mine]
    high = extrema.high[mine]
    if np.any(high[1:] == high[:-1]):
        raise SpanError(f"fold {fold_ms}: two consecutive extremes have the same side")
    if np.any(extreme_ms < run_start_ms) or np.any(extreme_ms > run_end_ms):
        raise SpanError(f"fold {fold_ms}: an extreme lies outside its run")
    known_ms = known(band.recv, fold_ms, run_end_ms)
    if np.any(np.diff(known_ms) <= 0):
        raise SpanError(f"fold {fold_ms}: the extremes are not in run order")
    tick = band.tick(list(extrema.price[mine]))
    return Turns(int(fold_ms), extreme_ms, tick, high, run_start_ms, known_ms, extreme(band, extreme_ms, tick))


def rows(fold: Turns, clock: np.ndarray, base: int = 0) -> Rows:
    """Every clock point that has a confirmed left extreme and a right extreme in the map.

    Left is the last extreme confirmed at the decision, right its successor.
    ``turn`` is ``base`` plus the index of the right extreme.
    """

    clock = np.asarray(clock, dtype=np.int64)
    if np.any(np.diff(clock) <= 0):
        raise SpanError("the clock must ascend")
    left = np.searchsorted(fold.known_ms, clock, side="right") - 1
    keep = (left >= 0) & (left + 1 < fold.known_ms.size)
    left, decision = left[keep], clock[keep]
    right = left + 1
    seen = Seen(
        fold_ms=np.full(decision.size, fold.fold_ms, dtype=np.int64),
        decision_ms=decision,
        left_ms=fold.extreme_ms[left],
        left_tick=fold.tick[left],
        left_at=fold.at[left],
        direction=np.where(fold.high[left], -1, 1).astype(np.int64),
    )
    return Rows(seen, base + right, fold.run_start_ms[left], fold.known_ms[right], fold.extreme_ms[right])


def join(parts: Sequence[Rows]) -> Rows:
    """Rows of several folds, one after the other."""

    if not parts:
        raise SpanError("no rows to join")
    seen = Seen(*(np.concatenate([getattr(part.seen, field.name) for part in parts]) for field in fields(Seen)))
    rest = (np.concatenate([getattr(part, name) for part in parts]) for name in ("turn", "run_start_ms", "hi", "right_ms"))
    return Rows(seen, *rest)


def positive(table: Rows, lead_ms: int, horizon_ms: int) -> np.ndarray:
    """The label of every row: the right extreme prints inside ``[lead_ms, horizon_ms]`` from the decision."""

    window(lead_ms, horizon_ms)
    remain_ms = table.right_ms - table.seen.decision_ms
    return early(remain_ms, lead_ms) & (remain_ms <= horizon_ms)
