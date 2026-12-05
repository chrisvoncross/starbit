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


def find(messages: list[Message], q: float = 2.0, hold_ms: int = 200, tick: float = 1.0) -> list[Turn]:
    """A turn is an extreme of one run. The scale is that run. The counter-move holds."""
    if not messages:
        return []
    if any(message.symbol != messages[0].symbol for message in messages):
        raise ValueError("one symbol")
    if q <= 0 or hold_ms < 0 or tick <= 0:
        raise ValueError("q, the hold and the tick are declared")
    pts = prices(messages)
    if len(pts) < 2:
        return []
    symbol = messages[0].symbol
    found: list[Turn] = []
    start = 0
    direction = 0
    peak = 0
    index = 1
    while index < len(pts):
        price = pts[index][1]
        origin = pts[start][1]
        if direction == 0:
            scale = max(float(tick), _mad([item[1] for item in pts[start : index + 1]]))
            if abs(price - origin) >= q * scale:
                direction = 1 if price > origin else -1
                peak = index
            index += 1
            continue
        top = pts[peak][1]
        if (price - top) * direction >= 0:
            peak = index
            index += 1
            continue
        scale = max(float(tick), _mad([item[1] for item in pts[start : peak + 1]]))
        if (top - price) * direction < q * scale:
            index += 1
            continue
        limit = top - direction * q * scale
        confirmed = _hold(pts, index, limit, hold_ms, below=direction == 1)
        if confirmed is None:
            index += 1
            continue
        found.append(Turn(symbol, pts[peak][0], top, confirmed, origin, pts[start][0], scale))
        start = peak
        direction = -direction
        peak = start
        continue
    return found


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


def y_of(turns: list[Turn], path: list[tuple[int, float]], t: int, hold_ms: int, tick: float) -> tuple[Turn, float] | None:
    """One voice per turn. t is the origin of that run. y is the tick distance from the mid there."""
    for turn in turns:
        if turn.origin_at != t or turn.confirmed < t + hold_ms:
            continue
        mid = _at(path, t)
        if mid is None:
            return None
        return turn, (turn.price - mid) / tick
    return None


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


def _at(path: list[tuple[int, float]], t: int) -> float | None:
    value = None
    for stamp, price in path:
        if stamp > t:
            break
        value = price
    return value


def _hold(path: list[tuple[int, float]], start: int, limit: float, hold_ms: int, below: bool) -> int | None:
    begin = path[start][0]
    for stamp, price in path[start:]:
        violated = price > limit if below else price < limit
        if stamp < begin + hold_ms:
            if violated:
                return None
            continue
        if violated:
            return None
        return begin + hold_ms
    return None
