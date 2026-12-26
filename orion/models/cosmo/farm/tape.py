"""Das Band. Eine Quelle: messages. Jeder Druck steht dort einmal.

Die gehörte Zahl liegt daneben, eine je Druck. past hält die Skalenbodenregel
nach dem Kürzen. Buch, Mid und Pfad sind der laufende Stand, keine zweite Rohfolge.
Der Leser schneidet die laufende Spalte. Ein Cache der Spalte gilt bis zum nächsten Anhängen.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right

import numpy as np

from orion.models.cosmo.config import BOOKS, KEEP_MS, LOOKBACK_MS
from orion.models.cosmo.farm.scale import Hear
from orion.models.cosmo.read.grammar import STREAMS


class Tape:
    """One log for one symbol. A query at ``t`` does not see a later row."""

    def __init__(self) -> None:
        self.symbol: int | None = None
        self.messages: list = []
        self._heard: list[float] = []
        self._past: dict[str, dict | None] = {name: None for name in STREAMS}
        self._at: dict[str, int | None] = {name: None for name in STREAMS}
        self._seq = 0
        self._live_book = {name: {} for name in BOOKS}
        self._book_undo = {name: [] for name in BOOKS}
        self._resting: dict[tuple[str, float], float] = {}
        self._mid_at: list[int] = []
        self._mid: list[float] = []
        self._path: list[tuple[int, float]] = []
        self._path_mid: float | None = None
        self._walk = None
        self._walk_marks: list[tuple] = []
        self._walk_upto = 0
        self._walk_key: tuple | None = None
        self._tick: float | None = None
        self._tick_stamp: int | None = None
        self._ready: dict[tuple[str, str], tuple[int, np.ndarray, np.ndarray]] = {}
        self._look_cache: tuple | None = None
        self._size_has: dict[str, bool | None] = {name: None for name in STREAMS}
        self._hear: dict[str, Hear] = {name: Hear() for name in STREAMS}
        self._size_t: dict[str, list[int]] = {name: [] for name in STREAMS}
        self._size_v: dict[str, list[float]] = {name: [] for name in STREAMS}
        self._col_t: dict[tuple[str, str], list[int]] = {}
        self._col_v: dict[tuple[str, str], list] = {}
        self._deal_path: list[tuple[int, float]] = []
        self._path_heard: list[float] = []
        self._deal_heard: list[float] = []
        self._path_hear = Hear()
        self._deal_hear = Hear()
        self._path_arrays_cache: tuple | None = None

    @property
    def seq(self) -> int:
        return self._seq

    def hold(self) -> dict:
        """The living tape. Resume restores this stand and does not rebuild it from the farm."""
        walk = None if self._walk is None else self._walk.snapshot()
        return {
            "symbol": self.symbol,
            "messages": list(self.messages),
            "heard": list(self._heard),
            "past": {name: None if past is None else dict(past) for name, past in self._past.items()},
            "at": dict(self._at),
            "seq": self._seq,
            "live_book": {name: dict(book) for name, book in self._live_book.items()},
            "book_undo": {name: list(undo) for name, undo in self._book_undo.items()},
            "resting": dict(self._resting),
            "mid_at": list(self._mid_at),
            "mid": list(self._mid),
            "path": list(self._path),
            "path_mid": self._path_mid,
            "walk": walk,
            "walk_marks": list(self._walk_marks),
            "walk_upto": self._walk_upto,
            "walk_key": self._walk_key,
            "tick": self._tick,
            "tick_stamp": self._tick_stamp,
        }

    @classmethod
    def restore(cls, held: dict) -> Tape:
        """Put back a held tape. The next append continues from the same stand."""
        from orion.models.cosmo.task.turn import Walk

        tape = cls()
        tape.symbol = held.get("symbol")
        tape.messages = list(held.get("messages") or [])
        tape._heard = list(held.get("heard") or [])
        held_past = held.get("past") or {}
        held_at = held.get("at") or {}
        tape._past = {name: None if held_past.get(name) is None else dict(held_past[name]) for name in STREAMS}
        tape._at = {name: held_at.get(name) for name in STREAMS}
        tape._seq = int(held.get("seq") or 0)
        held_book = held.get("live_book") or {}
        held_undo = held.get("book_undo") or {}
        tape._live_book = {name: dict(held_book.get(name) or {}) for name in BOOKS}
        tape._book_undo = {name: list(held_undo.get(name) or []) for name in BOOKS}
        tape._resting = dict(held.get("resting") or {})
        tape._mid_at = list(held.get("mid_at") or [])
        tape._mid = list(held.get("mid") or [])
        tape._path = list(held.get("path") or [])
        tape._path_mid = held.get("path_mid")
        tape._walk_marks = list(held.get("walk_marks") or [])
        tape._walk_upto = int(held.get("walk_upto") or 0)
        key = held.get("walk_key")
        tape._walk_key = None if key is None else tuple(key)
        if held.get("walk") is not None:
            tape._walk = Walk()
            tape._walk.restore(tuple(held["walk"]))
        tape._ready.clear()
        tape._look_cache = None
        tape._path_arrays_cache = None
        tape._tick = held.get("tick")
        tape._tick_stamp = held.get("tick_stamp")
        if tape._tick is None:
            tape._read_tick()
        tape._rebuild()
        return tape

    def stamps(self) -> list[int]:
        return [message.recv_ms for message in self.messages]

    def heard(self, start: int, end: int | None) -> list[float]:
        return self._heard[start:end]

    def until(self, line: int) -> tuple:
        """Every print at or before ``line``. Later prints stay out."""
        end = bisect_right(self.messages, line, key=lambda message: message.recv_ms)
        return tuple(self.messages[:end])

    def pack_span(self, t: int, lookback: int, seq_len: int) -> tuple[int, int]:
        """The closed lookback window, capped to the last ``seq_len`` prints."""
        end = bisect_right(self.messages, t, key=lambda message: message.recv_ms)
        start = bisect_left(self.messages, t - lookback, key=lambda message: message.recv_ms)
        if end - start > seq_len:
            start = end - seq_len
        return start, end

    def trim(self, t: int, hold_from: int | None = None) -> int:
        """Drop rows older than ``KEEP_MS``. Keep the last row of each stream and ``hold_from``."""
        keep_from = t - KEEP_MS
        path_from = keep_from if hold_from is None else min(keep_from, hold_from)
        dropped_path = self._trim_path(path_from)
        dropped = self._trim_messages(keep_from)
        if not dropped and dropped_path == 0:
            return 0
        for stream, values in dropped.items():
            if values:
                self._past[stream] = _fold_past(self._past[stream], values)
        for stream in BOOKS:
            undo = self._book_undo[stream]
            cut = 0
            while cut < len(undo) and undo[cut][0] < keep_from:
                cut += 1
            if cut:
                del undo[:cut]
        self._ready.clear()
        self._look_cache = None
        self._path_arrays_cache = None
        if dropped_path:
            self._walk_marks = []
            self._walk_upto = 0
            self._walk = None
            self._walk_key = None
        if dropped:
            self._refresh_at()
            self._read_tick()
            self._rebuild()
        elif dropped_path:
            self._rebuild_path_heard()
        return dropped_path

    def _trim_messages(self, keep_from: int) -> dict[str, list[float]]:
        cut = bisect_left(self.messages, keep_from, key=lambda message: message.recv_ms)
        dropped: dict[str, list[float]] = {}
        if cut <= 0:
            return dropped
        live = {message.stream for message in self.messages[cut:]}
        last = {}
        for index, message in enumerate(self.messages[:cut]):
            if message.stream not in live:
                last[message.stream] = index
        keep = set(last.values())
        if len(keep) == cut:
            return dropped
        rows = [index for index in range(cut) if index in keep] + list(range(cut, len(self.messages)))
        gone = [index for index in range(cut) if index not in keep]
        for index in gone:
            message = self.messages[index]
            if message.value is None:
                continue
            dropped.setdefault(message.stream, []).append(float(message.value))
        self.messages = [self.messages[index] for index in rows]
        self._heard = [self._heard[index] for index in rows]
        return dropped

    def _trim_path(self, path_from: int) -> int:
        cut = bisect_left(self._mid_at, path_from)
        if cut >= len(self._mid_at) and self._mid_at:
            cut = len(self._mid_at) - 1
        if cut > 0:
            del self._mid_at[:cut]
            del self._mid[:cut]
        drop = bisect_left(self._path, path_from, key=lambda row: row[0])
        if drop >= len(self._path) and self._path:
            drop = len(self._path) - 1
        if drop > 0:
            del self._path[:drop]
            del self._path_heard[:drop]
        deal_drop = bisect_left(self._deal_path, path_from, key=lambda row: row[0])
        if deal_drop >= len(self._deal_path) and self._deal_path:
            deal_drop = len(self._deal_path) - 1
        if deal_drop > 0:
            del self._deal_path[:deal_drop]
            del self._deal_heard[:deal_drop]
        return drop if self._path or drop else deal_drop

    def tick_at(self, t: int) -> float | None:
        """The symbol tick at or before ``t``. The contract print writes it once."""
        if self._tick is None or self._tick_stamp is None or self._tick_stamp > t:
            return None
        return self._tick

    def _note_tick(self, message) -> None:
        if message.stream != "contract":
            return
        for name, number in message.columns:
            if name == "price_unit" and number is not None and float(number) > 0:
                self._tick = float(number)
                self._tick_stamp = message.recv_ms
                return

    def _read_tick(self) -> None:
        self._tick = None
        self._tick_stamp = None
        for message in self.messages:
            self._note_tick(message)

    def _refresh_at(self) -> None:
        self._at = {name: None for name in STREAMS}
        for message in self.messages:
            self._at[message.stream] = message.recv_ms

    def append(self, message, hold_from: int | None = None) -> int:
        if message.stream not in STREAMS:
            raise ValueError("not a stream")
        if self.symbol is None:
            self.symbol = message.symbol
        elif message.symbol != self.symbol:
            raise ValueError("one symbol")
        last = self._at[message.stream]
        if last is not None and message.recv_ms < last:
            raise ValueError("a tape is appended in time")
        self.messages.append(message)
        self._heard.append(0.0)
        self._look_cache = None
        self._ready.clear()
        self._path_arrays_cache = None
        self._at[message.stream] = message.recv_ms
        self._seq += 1
        self._note_tick(message)
        if message.value is None:
            return self.trim(message.recv_ms, hold_from)
        if message.stream in BOOKS:
            if message.side not in ("bid", "ask"):
                raise ValueError("a depth message names a side")
            if message.size is None or message.size < 0:
                raise ValueError("a size is zero or more")
            level = (message.side, float(message.value))
            live = self._live_book[message.stream]
            self._book_undo[message.stream].append((message.recv_ms, level, live.get(level)))
            live[level] = (message.recv_ms, float(message.size))
            if message.stream == "depth":
                self._rest_book(message)
        self._heard[-1] = self._note_print(message, path_heard=True)
        return self.trim(message.recv_ms, hold_from)

    def _check_size(self, message) -> None:
        held = self._size_has[message.stream]
        now = message.size is not None
        if held is None:
            self._size_has[message.stream] = now
            return
        if held != now:
            raise ValueError("a quantity is on every row or on none")

    def _note_print(self, message, *, path_heard: bool) -> float:
        """Write the running columns of one valued print. Append and rebuild share this."""
        self._check_size(message)
        heard = self._hear[message.stream].push(message.recv_ms, float(message.value), self._past[message.stream])
        if message.size is not None:
            self._size_t[message.stream].append(message.recv_ms)
            self._size_v[message.stream].append(float(message.size))
        for name, number in message.columns:
            key = (name, message.stream)
            self._col_t.setdefault(key, []).append(message.recv_ms)
            self._col_v.setdefault(key, []).append(number)
        if message.stream == "deal":
            self._deal_path.append((message.recv_ms, float(message.value)))
            if path_heard:
                self._deal_heard.append(self._deal_hear.push(message.recv_ms, float(message.value)))
        return heard

    @classmethod
    def from_messages(cls, messages: list) -> Tape:
        tape = cls()
        for message in sorted(messages, key=lambda item: item.recv_ms):
            tape.append(message)
        return tape

    def points(self, stream: str, t: int) -> tuple[tuple[int, float], ...]:
        return self.series(stream, "value", t)

    def sizes(self, stream: str, t: int) -> tuple[tuple[int, float], ...]:
        return self.series(stream, "size", t)

    def mids(self, t: int) -> tuple[tuple[int, float], ...]:
        end = bisect_right(self._mid_at, t)
        return tuple(zip(self._mid_at[:end], self._mid[:end]))

    def mid_at(self, t: int) -> tuple[int, float] | None:
        """The last mid at or before ``t``. Later mids stay out."""
        end = bisect_right(self._mid_at, t)
        if end == 0:
            return None
        return self._mid_at[end - 1], self._mid[end - 1]

    def price_path(self) -> list[tuple[int, float]]:
        """The mid when it changes. Deals, when the book never does."""
        if self._path:
            return self._path
        return self._deal_path

    def path_view(self, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Path stamps, values, and heard looks at or before ``t``. Arrays stay until the next path write."""
        stamps, values, heard = self._path_arrays()
        if stamps.size == 0:
            return stamps, values, heard
        end = int(np.searchsorted(stamps, t, side="right"))
        return stamps[:end], values[:end], heard[:end]

    def path_fit(self, t: int) -> tuple[float, float, float, float] | None:
        """Lookback hearing of the path at ``t``. Same equation as ``fit_last`` on that slice."""
        hear = self._path_hear if self._path else self._deal_hear
        if not hear.t:
            return None
        end = bisect_right(hear.t, t)
        if end == 0:
            return None
        start = bisect_left(hear.t, t - LOOKBACK_MS, lo=0, hi=end)
        _heard, loc, scale = hear.fit_last_span(start, end)
        return loc, scale, float(hear.v[start]), float(hear.v[end - 1])

    def path_heard(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """Heard path values at or before ``t``. Written when the path point arrived."""
        stamps, _values, heard = self.path_view(t)
        return stamps, heard

    def _path_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hear = self._path_hear if self._path else self._deal_hear
        heard = self._path_heard if self._path else self._deal_heard
        key = (bool(self._path), len(hear.t), len(heard))
        hit = self._path_arrays_cache
        if hit is not None and hit[0] == key:
            return hit[1]
        packed = (
            np.asarray(hear.t, dtype=np.int64),
            np.asarray(hear.v, dtype=np.float64),
            np.asarray(heard, dtype=np.float64),
        )
        self._path_arrays_cache = (key, packed)
        return packed

    def catch_walk(self, hold_ms: int, tick: float) -> None:
        """Advance the kept walk over every path point that has arrived."""
        from orion.models.cosmo.task.turn import Walk

        path = self.price_path()
        source = "mid" if self._path else "deal"
        key = (source, hold_ms, tick, self.symbol)
        if self._walk_key != key:
            self._walk = Walk()
            self._walk_marks = []
            self._walk_upto = 0
            self._walk_key = key
        if not path or self.symbol is None:
            return
        while self._walk_upto < len(path):
            self._walk_upto += 1
            self._walk.extend(path, self.symbol, hold_ms, tick, closed=False, limit=self._walk_upto)
            self._walk_marks.append(self._walk.snapshot())

    def walk_at(self, line: int, hold_ms: int, tick: float):
        """The walk after the path points at or before ``line``. Later points stay out."""
        from orion.models.cosmo.task.turn import Walk

        self.catch_walk(hold_ms, tick)
        path = self.price_path()
        end = bisect_right(path, line, key=lambda item: item[0])
        walk = Walk()
        if end:
            walk.restore(self._walk_marks[end - 1])
            walk.extend(path, self.symbol, hold_ms, tick, closed=False, limit=end, now=line)
        return walk, end

    def column(self, field: str, stream: str) -> tuple[np.ndarray, np.ndarray]:
        """Times and values from messages, sorted by time then value. One array until the next append."""
        hit = self._ready.get((field, stream))
        if hit is not None and hit[0] == self._seq:
            return hit[1], hit[2]
        times, raw = self._column_rows(field, stream)
        n = len(times)
        if n == 0:
            empty_t = np.empty(0, np.int64)
            empty_v = np.empty(0, np.float64)
            self._ready[(field, stream)] = (self._seq, empty_t, empty_v)
            return empty_t, empty_v
        if raw and all(isinstance(item, int) and not isinstance(item, bool) for item in raw):
            values = np.asarray(raw, dtype=np.int64)
        else:
            values = np.asarray([float(item) for item in raw], dtype=np.float64)
        if n > 1:
            order = np.lexsort((values, times))
            times = np.ascontiguousarray(times[order])
            values = np.ascontiguousarray(values[order])
        self._ready[(field, stream)] = (self._seq, times, values)
        return times, values

    def _column_rows(self, field: str, stream: str) -> tuple[np.ndarray, list]:
        if field == "value":
            hear = self._hear[stream]
            return np.asarray(hear.t, dtype=np.int64), list(hear.v)
        if field == "size":
            return np.asarray(self._size_t[stream], dtype=np.int64), list(self._size_v[stream])
        key = (field, stream)
        return np.asarray(self._col_t.get(key, []), dtype=np.int64), list(self._col_v.get(key, []))

    def mid_column(self) -> tuple[np.ndarray, np.ndarray]:
        """The mid in append order. One array until the next mid."""
        hit = self._ready.get(("mid", ""))
        if hit is not None and hit[0] == len(self._mid_at):
            return hit[1], hit[2]
        times = np.asarray(self._mid_at, dtype=np.int64)
        column = np.asarray(self._mid, dtype=np.float64)
        self._ready[("mid", "")] = (len(self._mid_at), times, column)
        return times, column

    def series(self, stream: str, field: str, t: int) -> tuple[tuple[int, float], ...]:
        """The named column at or before ``t``, in append order."""
        if field == "value":
            times, raw = self._hear[stream].t, self._hear[stream].v
        elif field == "size":
            times, raw = self._size_t[stream], self._size_v[stream]
        else:
            key = (field, stream)
            times, raw = self._col_t.get(key, []), self._col_v.get(key, [])
        end = bisect_right(times, t)
        return tuple((int(times[index]), float(raw[index])) for index in range(end))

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
        mid = (max(bids) + min(asks)) / 2
        self._mid_at.append(message.recv_ms)
        self._mid.append(mid)
        if mid != self._path_mid:
            self._path.append((message.recv_ms, mid))
            self._path_heard.append(self._path_hear.push(message.recv_ms, mid))
            self._path_mid = mid

    def _rebuild(self) -> None:
        """Rebuild running columns from ``messages``. Resume and trim call this once."""
        self._size_has = {name: None for name in STREAMS}
        self._hear = {name: Hear() for name in STREAMS}
        self._size_t = {name: [] for name in STREAMS}
        self._size_v = {name: [] for name in STREAMS}
        self._col_t = {}
        self._col_v = {}
        self._deal_path = []
        self._deal_hear = Hear()
        self._path_arrays_cache = None
        for message in self.messages:
            if message.value is None:
                continue
            self._note_print(message, path_heard=False)
        self._rebuild_path_heard()

    def _rebuild_path_heard(self) -> None:
        self._path_hear = Hear()
        self._path_heard = [self._path_hear.push(stamp, value) for stamp, value in self._path]
        self._deal_hear = Hear()
        self._deal_heard = [self._deal_hear.push(stamp, value) for stamp, value in self._deal_path]
        self._path_arrays_cache = None


def _fold_past(past: dict | None, values: list[float]) -> dict | None:
    if not values:
        return past
    origin = float(past["origin"]) if past and past["n"] else float(values[0])
    held = 0 if past is None else int(past["n"])
    total = 0.0 if past is None else float(past["sum"])
    square = 0.0 if past is None else float(past["sq"])
    for value in values:
        delta = float(value) - origin
        held += 1
        total += delta
        square += delta * delta
    return {"n": held, "sum": total, "sq": square, "origin": origin}
