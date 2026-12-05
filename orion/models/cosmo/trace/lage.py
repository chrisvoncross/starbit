"""Die Lage einer Spanne. Je Name der Median. Die Reihenfolge trägt nichts."""

from __future__ import annotations

from orion.models.cosmo.usual import median


def lage(columns: dict[str, list[float | None]]) -> tuple[tuple[str, float], ...]:
    found: list[tuple[str, float]] = []
    for name in sorted(columns):
        values = [value for value in columns[name] if value is not None]
        if not values:
            continue
        found.append((name, median(values)))
    return tuple(found)
