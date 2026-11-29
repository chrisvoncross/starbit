"""Der Richter. Er schaut, ob eine Lesart die Wende besser trifft als die dumme Linie. Wenn nein, fliegt sie weg. Wenn ja, bleibt sie."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Row:
    symbol: int
    turn: int
    confirmed: int
    y: float
    guess: float


def skill(rows: list[Row], cut: int, usual: dict[int, float]) -> float | None:
    """Median skill of the voices that confirm inside the cut.

    Moments that name the same turn are one voice. A confirmation past the
    cut is dropped. The usual number is the learn-hour median of that market.
    """
    grouped: dict[tuple[int, int], list[Row]] = defaultdict(list)
    for row in rows:
        if row.confirmed > cut:
            continue
        grouped[(row.symbol, row.turn)].append(row)
    scores: list[float] = []
    for (symbol, _), group in grouped.items():
        answer = group[0].y
        if any(item.y != answer for item in group):
            raise ValueError("one turn has two answers")
        if symbol not in usual:
            continue
        guess = sum(item.guess for item in group) / len(group)
        seen = abs(guess - answer)
        blind = abs(usual[symbol] - answer)
        if blind == 0:
            continue
        scores.append(1.0 - seen / blind)
    if not scores:
        return None
    scores.sort()
    mid = len(scores) // 2
    if len(scores) % 2:
        return scores[mid]
    return (scores[mid - 1] + scores[mid]) / 2


def bar(looks: int, scatter: float) -> float:
    """How far a skill must clear zero once a slice has been looked at often.

    ``sqrt(2 log looks)`` is the expected largest of ``looks`` standard
    normals. One look has bar 0, so only a strict gain over the usual line
    counts. The scatter is the unit.
    """
    if looks < 1 or scatter < 0:
        raise ValueError("looks and scatter must be usable")
    if looks == 1:
        return 0.0
    return scatter * math.sqrt(2.0 * math.log(looks))


def keeps(score: float, looks: int, repeats: list[float]) -> bool:
    """A reading stays only when a repeat gives the bar a unit and the score clears it."""
    if len(repeats) < 2:
        return False
    mean = sum(repeats) / len(repeats)
    scatter = math.sqrt(sum((item - mean) ** 2 for item in repeats) / len(repeats))
    return score > bar(looks, scatter)
