"""Die Listen. Eine Lesart, die der Richter behält, kommt auf eine Liste. Ein Kind darf nur zwei Eltern von derselben Liste haben. So frisst der erste Gewinner nicht alle anderen Linien."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Reading:
    island: int
    name: str
    kind: str
    parents: tuple[str, ...] = ()


class Islands:
    def __init__(self, count: int, seats: int, path: Path) -> None:
        if count < 1 or seats < 1:
            raise ValueError("islands and seats are declared before any look")
        self.count = count
        self.seats = seats
        self.path = path
        self.alive: list[list[tuple[Reading, float]]] = [[] for _ in range(count)]
        self.memory: list[tuple[str, float]] = []
        if path.exists():
            self._load()

    def change(self, island: int, name: str, parent: str | None = None) -> Reading:
        self._island(island)
        parents = (parent,) if parent else ()
        return Reading(island, name, "change", parents)

    def child(self, island: int, name: str, first: str, second: str) -> Reading:
        self._island(island)
        if first == second:
            raise ValueError("a child needs two parents")
        living = {item.name for item, _ in self.alive[island]}
        if first not in living or second not in living:
            raise ValueError("parents must be alive on this island")
        return Reading(island, name, "child", (first, second))

    def note(self, reading: Reading, score: float, kept: bool) -> None:
        self._island(reading.island)
        if not kept:
            self.memory.append((reading.name, score))
            self._save()
            return
        seats = self.alive[reading.island]
        if any(item.name == reading.name for item, _ in seats):
            raise ValueError("a reading is noted once")
        if len(seats) >= self.seats:
            worst = min(range(len(seats)), key=lambda index: seats[index][1])
            if score <= seats[worst][1]:
                self.memory.append((reading.name, score))
                self._save()
                return
            self.memory.append((seats[worst][0].name, seats[worst][1]))
            del seats[worst]
        seats.append((reading, score))
        self._save()

    def _island(self, island: int) -> None:
        if island < 0 or island >= self.count:
            raise ValueError("no such island")

    def _save(self) -> None:
        body = {
            "count": self.count,
            "seats": self.seats,
            "alive": [
                [{"reading": asdict(reading), "score": score} for reading, score in seats]
                for seats in self.alive
            ],
            "memory": self.memory,
        }
        self.path.write_text(json.dumps(body), encoding="utf-8")

    def _load(self) -> None:
        body = json.loads(self.path.read_text(encoding="utf-8"))
        if body["count"] != self.count or body["seats"] != self.seats:
            raise ValueError("the declared islands changed")
        self.alive = [
            [
                (
                    Reading(
                        item["reading"]["island"],
                        item["reading"]["name"],
                        item["reading"]["kind"],
                        tuple(item["reading"]["parents"]),
                    ),
                    item["score"],
                )
                for item in seats
            ]
            for seats in body["alive"]
        ]
        self.memory = [tuple(item) for item in body["memory"]]
