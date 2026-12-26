"""Das Label. Die bestätigte Wende. Das einzige Modul, das hinter t liest."""

from __future__ import annotations

from dataclasses import dataclass

from orion.models.cosmo.config import LEAD_MS
from orion.models.cosmo.farm.stream import Message
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.task.mark import scale_at, scale_on, tick_at


@dataclass(frozen=True)
class Turn:
    symbol: int
    at: int
    price: float
    confirmed: int
    origin: float
    origin_at: int
    scale: float


def find(messages: list[Message], hold_ms: int = LEAD_MS, tick: float | None = None) -> list[Turn]:
    """A turn is the extreme. The other way holds. The size is not a gate."""
    if not messages:
        return []
    if any(message.symbol != messages[0].symbol for message in messages):
        raise ValueError("one symbol")
    tape = Tape.from_messages(messages)
    if tick is None:
        tick = tick_at(tape, messages[-1].recv_ms)
    if tick is None:
        return []
    return find_points(tape.price_path(), messages[0].symbol, hold_ms, tick)


class Walk:
    """One pass over a path that can grow. A new point continues where the last call stopped."""

    def __init__(self) -> None:
        self.start = 0
        self.direction = 0
        self.peak = 0
        self.index = 1
        self.turns: list[Turn] = []

    def extend(self, points: list[tuple[int, float]], symbol: int, hold_ms: int, tick: float, closed: bool = False, limit: int | None = None, now: int | None = None) -> None:
        if hold_ms < 0 or tick <= 0:
            raise ValueError("the hold and the tick are declared")
        stop = len(points) if limit is None else min(len(points), limit)
        while self.index < stop:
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
            confirmed = _hold(points, self.index, top, hold_ms, high=self.direction == 1, stop=stop, now=now)
            if confirmed is None or confirmed < 0:
                if confirmed is None and not closed:
                    return
                self.index += 1
                continue
            scale = scale_on(points, confirmed, tick)
            if scale is None:
                self.index += 1
                continue
            self.turns.append(Turn(symbol, points[self.peak][0], top, confirmed, points[self.start][1], points[self.start][0], scale))
            self.start = self.peak
            self.direction = -self.direction
            self.peak = self.start

    def rewind(self, drop: int) -> None:
        """Forget path points before ``drop``. Indices stay on the kept tail."""
        if drop <= 0:
            return
        self.start = max(0, self.start - drop)
        self.peak = max(0, self.peak - drop)
        self.index = max(0, self.index - drop)

    def snapshot(self) -> tuple[int, int, int, int, tuple[Turn, ...]]:
        """The walk state. A later restore continues from the same point."""
        return (self.start, self.direction, self.peak, self.index, tuple(self.turns))

    def restore(self, snap: tuple[int, int, int, int, tuple[Turn, ...]]) -> None:
        """Put back a snapshot. The next extend continues where that snapshot stopped."""
        self.start, self.direction, self.peak, self.index, turns = snap
        self.turns = list(turns)


def find_points(points: list[tuple[int, float]], symbol: int, hold_ms: int, tick: float) -> list[Turn]:
    """The same turns as ``find``, read off a price path."""
    walk = Walk()
    walk.extend(points, symbol, hold_ms, tick, closed=True)
    return walk.turns


def prices(messages: list[Message]) -> list[tuple[int, float]]:
    """The mid when the book has both sides. Deals, when the book never does."""
    return Tape.from_messages(messages).price_path()


def held(turn: Turn, named_at: int, hold_ms: int = LEAD_MS) -> bool:
    """The naming stamp sits in this turn's window."""
    return turn.origin_at <= named_at <= turn.at - hold_ms


def turn_at(turns: list[Turn], named_at: int, hold_ms: int = LEAD_MS) -> Turn | None:
    """The one turn whose naming window holds ``named_at``. The net chose the stamp."""
    found = [turn for turn in turns if held(turn, named_at, hold_ms)]
    return found[0] if len(found) == 1 else None


def heading(tape: Tape, line: int, hold_ms: int = LEAD_MS) -> float:
    """Open run is 1 up and -1 down. The last finished turn is used only before a run starts."""
    tick = tick_at(tape, line)
    if tick is not None:
        walk, _end = tape.walk_at(line, hold_ms, tick)
        if walk.direction != 0:
            return float(walk.direction)
    from orion.models.cosmo.read.grammar import parse
    from orion.models.cosmo.read.interpret import at

    price = at(parse("turn"), tape, line)
    origin = at(parse("origin"), tape, line)
    if price is not None and origin is not None and price != origin:
        return 1.0 if price > origin else -1.0
    return 0.0


def past(turns: list[Turn], t: int) -> list[Message]:
    """The confirmed extreme price, origin and scale at or before t."""
    rows: list[Message] = []
    for turn in turns:
        if turn.confirmed > t:
            continue
        rows.append(Message(turn.symbol, "turn", turn.confirmed, turn.price))
        rows.append(Message(turn.symbol, "origin", turn.confirmed, turn.origin))
        rows.append(Message(turn.symbol, "scale", turn.confirmed, turn.scale))
    return rows


def advance(tape: Tape, walker: Walk, message: Message, symbol: int, hold_ms: int = LEAD_MS) -> tuple[list[tuple[int, float]], list[Turn]]:
    """Append one print, keep the walk, and return the path plus newly confirmed turns."""
    path = tape.price_path()
    hold = path[walker.start][0] if path and walker.start < len(path) else None
    dropped = tape.append(message, hold)
    if dropped:
        walker.rewind(dropped)
    path = tape.price_path()
    tick = tick_at(tape, message.recv_ms)
    before = len(walker.turns)
    if tape.symbol is not None and tick is not None:
        walker.extend(path, symbol, hold_ms, tick, now=message.recv_ms)
    fresh = walker.turns[before:]
    walker.turns.clear()
    hold = path[walker.start][0] if path and walker.start < len(path) else None
    kept = []
    for turn in fresh:
        scale = scale_at(tape, turn.confirmed)
        if scale is None:
            continue
        turn = Turn(turn.symbol, turn.at, turn.price, turn.confirmed, turn.origin, turn.origin_at, scale)
        kept.append(turn)
        for leaf in past([turn], turn.confirmed):
            tape.append(leaf, hold)
    path = tape.price_path()
    return path, kept


def _hold(path: list[tuple[int, float]], start: int, extreme: float, hold_ms: int, high: bool, stop: int | None = None, now: int | None = None) -> int | None:
    """The confirmation time. ``None`` means the living clock has not reached it yet."""
    begin = path[start][0]
    end = len(path) if stop is None else stop
    for stamp, price in path[start:end]:
        violated = price >= extreme if high else price <= extreme
        if violated:
            return -1
        if stamp >= begin + hold_ms:
            return begin + hold_ms
    if now is not None and now >= begin + hold_ms:
        return begin + hold_ms
    return None
