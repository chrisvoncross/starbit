"""Der Schnitt. Er legt die Stunden auf die Uhr. Die Grenzen sind ein Parameter, keine Messung."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Hours:
    front: tuple[int, int]
    back: tuple[int, int]
    middle: tuple[int, int]
    last: tuple[int, int]
    back_hours: tuple[tuple[int, int], ...] = ()

    def backs(self) -> tuple[tuple[int, int], ...]:
        """One entry per back hour. Empty means the whole back interval is that hour."""
        return self.back_hours or (self.back,)

    def bucket(self, at: int) -> tuple[int, int] | None:
        """The hour that holds this instant. A confirmation past its end is another hour."""
        role = self.role(at)
        if role == "front":
            return self.front
        if role == "middle":
            return self.middle
        if role == "last":
            return self.last
        if role != "back":
            return None
        for start, end in self.backs():
            if start <= at < end:
                return (start, end)
        return None

    def role(self, at: int) -> str | None:
        for name in ("front", "back", "middle", "last"):
            start, end = getattr(self, name)
            if start <= at < end:
                return name
        return None

    def learn(self, at: int) -> bool:
        return self.role(at) in ("front", "back")
