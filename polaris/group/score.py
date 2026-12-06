"""The quality of a rule is its precision in rows.

A fire on a row whose extreme is outside the horizon is a miss. Counting a
turn as hit when any one of its rows is positive lets a rule fire early and
still win. Under ``min_hits`` hit turns the precision is zero, so a handful
of rows cannot win. Turns stay in the log and do not rank.

``split`` cuts the decision clock into discover and read. Both are half-open,
read lies after discover, and what is in neither is not returned.

No WRAcc. A quality that rewards a large group is not the target.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class GroupError(ValueError):
    """The ranges overlap, read does not lie after discover, or ``min_hits`` is not a count."""


@dataclass(frozen=True)
class Score:
    """One rule on one range. ``fires`` and ``hits`` are rows. ``turns`` and ``hit_turns`` are right extremes."""

    fires: int
    hits: int
    turns: int
    hit_turns: int
    min_hits: int

    @property
    def misses(self) -> int:
        """Turns the rule fired on and did not hit."""

        return self.turns - self.hit_turns

    @property
    def reached(self) -> bool:
        return self.hit_turns >= self.min_hits

    @property
    def ratio(self) -> float:
        """Hit rows over fired rows, before ``min_hits`` is asked."""

        return self.hits / self.fires if self.fires else 0.0

    @property
    def precision(self) -> float:
        """The quality: the ratio, or zero under ``min_hits``."""

        return self.ratio if self.reached else 0.0


def hits(min_hits: int) -> int:
    if isinstance(min_hits, bool) or not isinstance(min_hits, (int, np.integer)) or min_hits < 1:
        raise GroupError(f"min_hits must be a whole number of turns, one or more, got {min_hits!r}")
    return int(min_hits)


def score(fire, positive, turn, min_hits: int) -> Score:
    """Count one rule. ``turn`` names the right extreme of each row."""

    fire = np.asarray(fire, dtype=bool)
    positive = np.asarray(positive, dtype=bool)
    turn = np.asarray(turn)
    if not fire.shape == positive.shape == turn.shape:
        raise GroupError("fire, positive and turn must have one value per row")
    hit = fire & positive
    return Score(
        fires=int(fire.sum()),
        hits=int(hit.sum()),
        turns=int(np.unique(turn[fire]).size),
        hit_turns=int(np.unique(turn[hit]).size),
        min_hits=hits(min_hits),
    )


def span(bounds, what: str) -> tuple[int, int]:
    """A half-open range ``[a, b)`` on the decision clock."""

    try:
        a, b = (int(edge) for edge in bounds)
    except (TypeError, ValueError) as exc:
        raise GroupError(f"{what} must be [a, b) in milliseconds, got {bounds!r}") from exc
    if a >= b:
        raise GroupError(f"{what} must be [a, b) with a < b, got [{a}, {b})")
    return a, b


def ranges(discover, read) -> tuple[tuple[int, int], tuple[int, int]]:
    """Discover and read as an order may state them: disjoint, read after discover."""

    first, second = span(discover, "discover"), span(read, "read")
    if second[0] < first[1]:
        raise GroupError(f"read {list(second)} must lie after discover {list(first)} and not overlap it")
    return first, second


def split(decision_ms, discover, read) -> tuple[np.ndarray, np.ndarray]:
    """Row masks for discover and read. A decision in neither range is in neither mask."""

    first, second = ranges(discover, read)
    decision_ms = np.asarray(decision_ms)
    return (
        (decision_ms >= first[0]) & (decision_ms < first[1]),
        (decision_ms >= second[0]) & (decision_ms < second[1]),
    )
