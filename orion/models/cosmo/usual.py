"""Der Median einer Zahlenliste. Er ist nicht die Zahl, die eine Marke behält."""

from __future__ import annotations


def median(values: list[float]) -> float:
    if not values:
        raise ValueError("a median needs a number")
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def usual(rows: dict[int, list[float]]) -> dict[int, float]:
    """One constant per symbol. The learn hours supply the numbers."""
    return {symbol: median(values) for symbol, values in rows.items() if values}
