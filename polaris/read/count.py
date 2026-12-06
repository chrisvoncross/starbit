"""One count of the frozen rule on the read range, after the embargo.

Every row hangs on a piece of the band. It begins at the earliest print the
row reads and ends at ``known_ms`` of its right extreme, where the label is
settled. ``edge`` is the latest end of any discover row, over all folds. A
read row stays only if its piece begins later than ``edge + embargo_ms``. The
condition reads the beginning of the read row, never its label.

The threshold is the number frozen on the discover range. No quantile is
taken here. The base rate is the positive rate of the kept read rows on which
the rule's column has a value. Under ``min_hits`` hit turns the count is not
a result. This module counts once and proposes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from polaris.group.score import Score, score
from polaris.select.rule import Rule


class ReadError(ValueError):
    """The embargo is negative, or there is no discover row to take the edge from."""


@dataclass(frozen=True)
class Reading:
    """The one count. ``rows`` are the read rows kept, ``valued`` those where the column has a value."""

    rule: Rule
    score: Score
    base_rate: float
    rows: int
    valued: int

    @property
    def result(self) -> bool:
        """Whether the count is a result: the rule reached ``min_hits`` on the read range."""

        return self.score.reached


def embargo(embargo_ms: int) -> int:
    if isinstance(embargo_ms, bool) or not isinstance(embargo_ms, (int, np.integer)) or embargo_ms < 0:
        raise ReadError(f"embargo_ms must be a whole number of milliseconds, zero or more, got {embargo_ms!r}")
    return int(embargo_ms)


def edge(hi) -> int:
    """The latest ``known_ms`` of a right extreme among the discover rows."""

    hi = np.asarray(hi)
    if hi.size == 0:
        raise ReadError("there is no discover row, so there is no edge to keep clear of")
    return int(hi.max())


def keep(lo, edge_ms: int, embargo_ms: int) -> np.ndarray:
    """Read rows whose piece begins after the edge plus the embargo."""

    return np.asarray(lo) > int(edge_ms) + embargo(embargo_ms)


def count(rule: Rule, values, positive, turn, min_hits: int) -> Reading:
    """Count the frozen rule on the kept read rows."""

    values = np.asarray(values, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    valued = np.isfinite(values)
    base_rate = float(positive[valued].mean()) if valued.any() else float("nan")
    return Reading(rule, score(rule.fire(values), positive, turn, min_hits), base_rate, int(values.size), int(valued.sum()))
