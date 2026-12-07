"""Das Label. Die bestätigte Wende. Das einzige Modul, das hinter t liest."""

from __future__ import annotations

from dataclasses import dataclass

from orion.models.cosmo.interpret import Message
from orion.models.cosmo.usual import median


@dataclass(frozen=True)
class Turn:
    symbol: int
    at: int
    price: float
    confirmed: int
    origin: float
    origin_at: int
    scale: float


def find(messages: list[Message], hold_ms: int = 200, tick: float = 1.0) -> list[Turn]:
    """A turn is the extreme. The other way holds. The size is not a gate."""
    if not messages:
        return []
    if any(message.symbol != messages[0].symbol for message in messages):
        raise ValueError("one symbol")
    return find_points(prices(messages), messages[0].symbol, hold_ms, tick)


class Walk:
    """One pass over a path that can grow. A new point continues where the last call stopped."""

    def __init__(self) -> None:
        self.start = 0
        self.direction = 0
        self.peak = 0
        self.index = 1
        self.turns: list[Turn] = []

    def extend(self, points: list[tuple[int, float]], symbol: int, hold_ms: int = 200, tick: float = 1.0, closed: bool = False) -> None:
        if hold_ms < 0 or tick <= 0:
            raise ValueError("the hold and the tick are declared")
        while self.index < len(points):
            price = points[self.index][1]
            if self.direction == 0:
                if price != points[self.start][1]:
                    self.direction = 1 if price > points[self.start][1] else -1
                    self.peak = self.index
                self.index += 1
                continue
            top = points[self.peak][1]
            if (price - top) * self.direction >= 0:
                self.peak = self.index
                self.index += 1
                continue
            confirmed = _hold(points, self.index, top, hold_ms, high=self.direction == 1)
            if confirmed is None or confirmed < 0:
                if confirmed is None and not closed:
                    return
                self.index += 1
                continue
            scale = max(float(tick), _mad([item[1] for item in points[self.start : self.peak + 1]]))
            self.turns.append(Turn(symbol, points[self.peak][0], top, confirmed, points[self.start][1], points[self.start][0], scale))
            self.start = self.peak
            self.direction = -self.direction
            self.peak = self.start


def find_points(points: list[tuple[int, float]], symbol: int, hold_ms: int = 200, tick: float = 1.0) -> list[Turn]:
    """The same turns as ``find``, read off a price path."""
    walk = Walk()
    walk.extend(points, symbol, hold_ms, tick, closed=True)
    return walk.turns


def prices(messages: list[Message]) -> list[tuple[int, float]]:
    """The mid when the book has both sides. Deals, when the book never does."""
    resting: dict[tuple[str, float], float] = {}
    points: list[tuple[int, float]] = []
    last: float | None = None
    for message in sorted(messages, key=lambda item: item.recv_ms):
        if message.stream != "depth":
            continue
        key = (message.side, message.value)
        if message.size == 0:
            resting.pop(key, None)
        else:
            resting[key] = message.size
        bids = [price for (side, price), size in resting.items() if side == "bid" and size > 0]
        asks = [price for (side, price), size in resting.items() if side == "ask" and size > 0]
        if not bids or not asks:
            continue
        mid = (max(bids) + min(asks)) / 2
        if mid != last:
            points.append((message.recv_ms, mid))
            last = mid
    if points:
        return points
    return [(message.recv_ms, message.value) for message in sorted(messages, key=lambda item: item.recv_ms) if message.stream == "deal"]


def past(turns: list[Turn], t: int, tick: float) -> list[Message]:
    """Turn, origin and scale whose confirmation is already at or before t."""
    rows: list[Message] = []
    for turn in turns:
        if turn.confirmed > t:
            continue
        rows.append(Message(turn.symbol, "turn", turn.confirmed, (turn.price - turn.origin) / tick))
        rows.append(Message(turn.symbol, "origin", turn.confirmed, turn.origin))
        rows.append(Message(turn.symbol, "scale", turn.confirmed, turn.scale))
    return rows


def _mad(values: list[float]) -> float:
    diffs = [abs(right - left) for left, right in zip(values, values[1:])]
    if not diffs:
        return 0.0
    return median(diffs)


def _hold(path: list[tuple[int, float]], start: int, extreme: float, hold_ms: int, high: bool) -> int | None:
    """The confirmation time. ``None`` means the path has not reached it yet."""
    begin = path[start][0]
    for stamp, price in path[start:]:
        violated = price >= extreme if high else price <= extreme
        if violated:
            return -1
        if stamp >= begin + hold_ms:
            return begin + hold_ms
    return None
