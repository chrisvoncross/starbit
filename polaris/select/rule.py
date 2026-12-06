"""Depth one on the discover range. One winner.

Every column, every threshold from the quantiles the order names. The
thresholds are ``np.quantile`` over the finite discover values of the column
and are frozen as numbers. Per threshold ``s`` two rules: ``x <= s`` and
``x > s``. A missing value fires neither.

The winner has the highest precision in rows, then the most hit turns, then
the earlier rule name. The name breaks a tie, not a second look. Row counts
do not rank. If no rule reaches ``min_hits`` there is no winner.

A column with fewer finite discover rows than ``min_hits`` does not run. No
search algorithm is needed for a loop over columns and thresholds, and none
is imported.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from polaris.group.score import Score, hits, score as count_rows

SIDES = ("<=", ">")
OK, CONSTANT, EMPTY, FEW = "ok", "constant", "empty", "few"


class SelectError(ValueError):
    """The quantiles are not a fixed ascending tuple, or the rows of a turn are not together."""


@dataclass(frozen=True)
class Rule:
    """One column, one side, one frozen threshold. ``quantile`` is where the threshold came from."""

    column: str
    side: str
    quantile: float
    threshold: float

    @property
    def name(self) -> str:
        return f"{self.column}{self.side}q{self.quantile!r}"

    def fire(self, values) -> np.ndarray:
        """Rows the rule fires on. A row without a finite value never fires."""

        values = np.asarray(values, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            passed = values <= self.threshold if self.side == SIDES[0] else values > self.threshold
        return passed & np.isfinite(values)


@dataclass(frozen=True)
class Column:
    """One column on the discover range: its state and its best rule, if it ran."""

    name: str
    state: str
    finite: int
    rule: Rule | None
    score: Score | None


@dataclass(frozen=True)
class Selection:
    """The winner, every column's line, and how many candidates ran."""

    winner: Rule | None
    score: Score | None
    columns: tuple[Column, ...]
    ran: int


def levels(quantiles: Sequence[float]) -> tuple[float, ...]:
    """Quantiles as an order may state them: in ``[0, 1]``, ascending, each once."""

    try:
        out = tuple(float(q) for q in quantiles)
    except (TypeError, ValueError) as exc:
        raise SelectError(f"quantiles must be numbers, got {quantiles!r}") from exc
    if not out or any(isinstance(q, bool) for q in quantiles) or not all(0.0 <= q <= 1.0 for q in out):
        raise SelectError(f"quantiles must lie in [0, 1], one or more, got {list(quantiles)!r}")
    if any(b <= a for a, b in zip(out, out[1:])):
        raise SelectError(f"quantiles must ascend and be named once each, got {list(quantiles)!r}")
    return out


def thresholds(values, quantiles: Sequence[float]) -> np.ndarray:
    """The frozen numbers: quantiles of the finite values. Empty when there is no finite value."""

    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.empty(0)
    return np.quantile(finite, levels(quantiles))


def groups(turn) -> np.ndarray:
    """Where each turn begins. The rows of one turn must stand together."""

    turn = np.asarray(turn)
    if turn.size == 0:
        return np.zeros(0, dtype=np.int64)
    begins = np.concatenate(([0], np.flatnonzero(np.diff(turn) != 0) + 1))
    if np.unique(turn[begins]).size != begins.size:
        raise SelectError("the rows of one turn must stand together")
    return begins


def rank(rule: Rule, score: Score) -> tuple[float, int, str]:
    """Sort key. Smaller is better: precision, then hit turns, then the name."""

    return (-score.precision, -score.hit_turns, rule.name)


def column(
    name: str,
    values,
    positive: np.ndarray,
    begins: np.ndarray,
    quantiles: Sequence[float],
    min_hits: int,
) -> Column:
    """Run one column: freeze its thresholds, count both rules of each, keep the best."""

    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    count = int(finite.sum())
    if count == 0:
        return Column(name, EMPTY, 0, None, None)
    if count < hits(min_hits):
        return Column(name, FEW, count, None, None)
    known = values[finite]
    cuts = np.quantile(known, levels(quantiles))
    state = CONSTANT if known.min() == known.max() else OK
    widths = np.diff(np.append(begins, values.size))
    turn_id = np.repeat(np.arange(begins.size), widths)
    best = None
    for side in SIDES:
        for index, quantile in enumerate(levels(quantiles)):
            rule = Rule(name, side, quantile, float(cuts[index]))
            scored = count_rows(rule.fire(values), positive, turn_id, min_hits)
            if best is None or rank(rule, scored) < rank(*best):
                best = (rule, scored)
    rule, scored = best
    return Column(name, state, count, rule, scored)


def choose(columns: Iterable[Column], quantiles: int) -> Selection:
    """The one winner over all columns that ran, or none when no rule reached ``min_hits``."""

    columns = tuple(columns)
    ran = [entry for entry in columns if entry.rule is not None]
    reached = [entry for entry in ran if entry.score.reached]
    if not reached:
        return Selection(None, None, columns, len(ran) * quantiles * len(SIDES))
    best = min(reached, key=lambda entry: rank(entry.rule, entry.score))
    return Selection(best.rule, best.score, columns, len(ran) * quantiles * len(SIDES))


def search(
    names: Sequence[str],
    values: np.ndarray,
    positive,
    turn,
    quantiles: Sequence[float],
    min_hits: int,
) -> Selection:
    """Depth one over a frame held as ``columns x rows``."""

    positive = np.asarray(positive, dtype=bool)
    begins = groups(turn)
    if len(names) != len(values):
        raise SelectError("one name per column")
    found = [column(name, series, positive, begins, quantiles, min_hits) for name, series in zip(names, values)]
    return choose(found, len(levels(quantiles)))

