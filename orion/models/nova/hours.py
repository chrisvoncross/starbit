"""The clock cut. One place assigns an hour to a role."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Cut:
    learn: tuple[int, ...]
    steer: tuple[int, ...]
    later: tuple[int, ...]

    def role(self, hour: int) -> str:
        if hour in self.learn:
            return "learn"
        if hour in self.steer:
            return "steer"
        if hour in self.later:
            return "later"
        raise KeyError(hour)


def cut_hours(hours: list[int] | tuple[int, ...], learn: int, steer: int) -> Cut:
    """Split one increasing clock. Later hours have to remain."""

    clock = tuple(int(hour) for hour in hours)
    if list(clock) != sorted(set(clock)):
        raise ValueError("hours must be a strictly increasing clock")
    if learn < 1 or steer < 0:
        raise ValueError("learn takes at least one hour and steer takes zero or more")
    if learn + steer >= len(clock):
        raise ValueError("later hours have to remain")
    return Cut(clock[:learn], clock[learn : learn + steer], clock[learn + steer :])
