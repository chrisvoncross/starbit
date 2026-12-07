"""Eine Reihe, spaltenweise. Roh: Zeitpunkt, Wert, Menge. Keine Feature-Matrix."""

from __future__ import annotations

from bisect import bisect_right

from orion.models.cosmo.grammar import STREAMS


class Tape:
    """Append-only columns for one symbol. A query at ``t`` does not see a later row."""

    def __init__(self) -> None:
        self.symbol: int | None = None
        self._recv = {name: [] for name in STREAMS}
        self._value = {name: [] for name in STREAMS}
        self._size = {name: [] for name in STREAMS}
        self._side: list[str] = []
        self._mid_at: list[int] = []
        self._mid: list[float] = []
        self._resting: dict[tuple[str, float], float] = {}
        self._cache: dict[tuple, tuple] = {}

    def append(self, message) -> None:
        if message.stream not in STREAMS:
            raise ValueError("not a stream")
        if self.symbol is None:
            self.symbol = message.symbol
        elif message.symbol != self.symbol:
            raise ValueError("one symbol")
        if self._recv[message.stream] and message.recv_ms < self._recv[message.stream][-1]:
            raise ValueError("a tape is appended in time")
        if message.stream == "depth":
            if message.side not in ("bid", "ask"):
                raise ValueError("a depth message names a side")
            if message.size < 0:
                raise ValueError("a size is zero or more")
            self._side.append(message.side)
            self._rest(message)
        self._recv[message.stream].append(message.recv_ms)
        self._value[message.stream].append(message.value)
        self._size[message.stream].append(message.size)
        self._cache.clear()

    @classmethod
    def from_messages(cls, messages: list) -> Tape:
        tape = cls()
        for message in sorted(messages, key=lambda item: item.recv_ms):
            tape.append(message)
        return tape

    def points(self, stream: str, t: int) -> tuple[tuple[int, float], ...]:
        return self._slice("value", stream, t)

    def sizes(self, stream: str, t: int) -> tuple[tuple[int, float], ...]:
        return self._slice("size", stream, t)

    def mids(self, t: int) -> tuple[tuple[int, float], ...]:
        key = ("mid", t)
        if key not in self._cache:
            end = bisect_right(self._mid_at, t)
            self._cache[key] = tuple(zip(self._mid_at[:end], self._mid[:end]))
        return self._cache[key]

    def price_path(self) -> list[tuple[int, float]]:
        """The mid when it changes. Deals, when the book never does."""
        last: float | None = None
        points: list[tuple[int, float]] = []
        for stamp, mid in zip(self._mid_at, self._mid):
            if mid != last:
                points.append((stamp, mid))
                last = mid
        if points:
            return points
        return list(zip(self._recv["deal"], self._value["deal"]))

    def _slice(self, field: str, stream: str, t: int) -> tuple[tuple[int, float], ...]:
        key = (field, stream, t)
        if key not in self._cache:
            recv = self._recv[stream]
            values = self._value[stream] if field == "value" else self._size[stream]
            end = bisect_right(recv, t)
            self._cache[key] = tuple(zip(recv[:end], values[:end]))
        return self._cache[key]

    def _rest(self, message) -> None:
        key = (message.side, message.value)
        if message.size == 0:
            self._resting.pop(key, None)
        else:
            self._resting[key] = message.size
        bids = [price for (side, price), size in self._resting.items() if side == "bid" and size > 0]
        asks = [price for (side, price), size in self._resting.items() if side == "ask" and size > 0]
        if not bids or not asks:
            return
        self._mid_at.append(message.recv_ms)
        self._mid.append((max(bids) + min(asks)) / 2)
