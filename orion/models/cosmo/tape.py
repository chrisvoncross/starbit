"""Eine Reihe, spaltenweise. Roh: Zeitpunkt, Wert, Menge. Keine Feature-Matrix."""

from __future__ import annotations

from bisect import bisect_right

import numpy as np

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
        self._ready: dict[tuple[str, str], tuple[int, np.ndarray, np.ndarray]] = {}
        self._col_at: dict[tuple[str, str], list[int]] = {}
        self._col: dict[tuple[str, str], list[float]] = {}
        self._rest: dict[str, list[tuple[int, tuple]]] = {name: [] for name in STREAMS}
        self._at: dict[str, int | None] = {name: None for name in STREAMS}

    def append(self, message) -> None:
        if message.stream not in STREAMS:
            raise ValueError("not a stream")
        if self.symbol is None:
            self.symbol = message.symbol
        elif message.symbol != self.symbol:
            raise ValueError("one symbol")
        last = self._at[message.stream]
        if last is not None and message.recv_ms < last:
            raise ValueError("a tape is appended in time")
        self._at[message.stream] = message.recv_ms
        for name, number in message.columns:
            key = (message.stream, name)
            self._col_at.setdefault(key, []).append(message.recv_ms)
            self._col.setdefault(key, []).append(float(number))
        if message.rest:
            self._rest[message.stream].append((message.recv_ms, message.rest))
        if message.value is None:
            return
        if message.stream == "depth":
            if message.side not in ("bid", "ask"):
                raise ValueError("a depth message names a side")
            if message.size is None or message.size < 0:
                raise ValueError("a size is zero or more")
            self._side.append(message.side)
            self._rest_book(message)
        self._recv[message.stream].append(message.recv_ms)
        self._value[message.stream].append(message.value)
        if message.size is None:
            if self._size[message.stream]:
                raise ValueError("a quantity is on every row or on none")
        else:
            if len(self._size[message.stream]) != len(self._recv[message.stream]) - 1:
                raise ValueError("a quantity is on every row or on none")
            self._size[message.stream].append(message.size)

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
        end = bisect_right(self._mid_at, t)
        return tuple(zip(self._mid_at[:end], self._mid[:end]))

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

    def column(self, field: str, stream: str) -> tuple[np.ndarray, np.ndarray]:
        """Times and values, sorted by time then value. One array until the next append."""
        if field not in ("value", "size"):
            times = np.asarray(self._col_at.get((stream, field), []), dtype=np.int64)
            values = np.asarray(self._col.get((stream, field), []), dtype=np.float64)
            n = len(times)
        elif field == "size" and len(self._size[stream]) == 0:
            times = np.empty(0, np.int64)
            values = np.empty(0, np.float64)
            n = 0
        else:
            n = len(self._recv[stream])
            values = self._value[stream] if field == "value" else self._size[stream]
            times = np.asarray(self._recv[stream], dtype=np.int64)
            values = np.asarray(values, dtype=np.float64)
        hit = self._ready.get((field, stream))
        if hit is not None and hit[0] == n:
            return hit[1], hit[2]
        column = np.asarray(values, dtype=np.float64)
        if n > 1:
            order = np.lexsort((column, times))
            times = np.ascontiguousarray(times[order])
            column = np.ascontiguousarray(column[order])
        self._ready[(field, stream)] = (n, times, column)
        return times, column

    def mid_column(self) -> tuple[np.ndarray, np.ndarray]:
        """The mid in append order. One array until the next mid."""
        n = len(self._mid_at)
        hit = self._ready.get(("mid", ""))
        if hit is not None and hit[0] == n:
            return hit[1], hit[2]
        times = np.asarray(self._mid_at, dtype=np.int64)
        column = np.asarray(self._mid, dtype=np.float64)
        self._ready[("mid", "")] = (n, times, column)
        return times, column

    def _slice(self, field: str, stream: str, t: int) -> tuple[tuple[int, float], ...]:
        recv = self._recv[stream]
        values = self._value[stream] if field == "value" else self._size[stream]
        end = bisect_right(recv, t)
        return tuple(zip(recv[:end], values[:end]))

    def series(self, stream: str, field: str, t: int) -> tuple[tuple[int, float], ...]:
        """The named column at or before ``t``. ``value`` and ``size`` are the two original ones."""
        if field == "value":
            return self.points(stream, t)
        if field == "size":
            return self.sizes(stream, t)
        times = self._col_at.get((stream, field), [])
        values = self._col.get((stream, field), [])
        end = bisect_right(times, t)
        return tuple(zip(times[:end], values[:end]))

    def _rest_book(self, message) -> None:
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
