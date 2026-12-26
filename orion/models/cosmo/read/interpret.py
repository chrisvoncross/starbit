"""Die Ausführung. Sie nimmt einen Vorschlag und die Daten, die bis zu diesem Augenblick da sind, und macht daraus eine Zahl."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from orion.models.cosmo.config import BOOKS
from orion.models.cosmo.farm.stream import Message
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.read.grammar import STREAMS, Term, abbreviations, bodies, parse


@dataclass(frozen=True)
class _Got:
    number: float | None
    at: int | None
    points: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class _View:
    tape: Tape
    t: int
    extra: tuple[Message, ...] = ()
    named: float | None = None
    held: float | None = None
    peak: float | None = None
    width: float | None = None


def at(sentence: Term, tape: Tape, t: int, extra: tuple[Message, ...] = (), named: float | None = None, held: float | None = None, peak: float | None = None, width: float | None = None) -> float | None:
    """The number the sentence names at t. A closed tape hides a later row."""
    return _eval(sentence, _View(tape, t, extra, named, held, peak, width)).number


def points_at(sentence: Term, tape: Tape, t: int) -> tuple[tuple[int, float], ...]:
    """The points of the sentence on this tape up to t."""
    return _eval(sentence, _View(tape, t)).points


def numbers_at(sentence: Term, tape: Tape, stamps: list[int], named: float | None = None) -> list[float | None]:
    """The number at each stamp. The sentence is walked once; a stamp reads that line."""
    if not stamps:
        return []
    if named is not None:
        return [at(sentence, tape, int(stamp), named=named) for stamp in stamps]
    made = _compile(sentence, tape, max(stamps))
    return made.read(stamps)


def interpret(sentence: Term, messages: list[Message], t: int, named: float | None = None, held: float | None = None, peak: float | None = None, width: float | None = None) -> float | None:
    """The number the sentence names at t. Nothing after t is readable."""
    return _once(sentence, messages, t, named, held, peak, width).number


def numbers(sentences: list[Term], messages: list[Message], t: int) -> list[float | None]:
    """Many sentences, one sort. The same number ``interpret`` would return."""
    ordered = _check(messages, t)
    view = _View(Tape.from_messages(ordered), t)
    return [_eval(sentence, view).number for sentence in sentences]


def series(sentence: Term, messages: list[Message], t: int) -> tuple[tuple[int, float], ...]:
    """The points of the sentence up to t."""
    return _once(sentence, messages, t).points


def _once(sentence: Term, messages: list[Message], t: int, named: float | None = None, held: float | None = None, peak: float | None = None, width: float | None = None) -> _Got:
    return _eval(sentence, _View(Tape.from_messages(_check(messages, t)), t, named=named, held=held, peak=peak, width=width))


def _check(messages: list[Message], t: int) -> tuple[Message, ...]:
    if any(message.recv_ms > t for message in messages):
        raise ValueError("a message is after t")
    if messages and any(message.symbol != messages[0].symbol for message in messages):
        raise ValueError("one symbol")
    for message in messages:
        if message.stream not in STREAMS:
            raise ValueError("not a stream")
        if message.stream in BOOKS and message.side not in ("bid", "ask"):
            raise ValueError("a depth message names a side")
        if message.stream in BOOKS and message.size < 0:
            raise ValueError("a size is zero or more")
    return tuple(sorted(messages, key=lambda message: message.recv_ms))


def _eval(sentence: Term, view: _View) -> _Got:
    t = view.t
    if sentence.grip in abbreviations():
        return _eval(parse(abbreviations()[sentence.grip]), view)
    if sentence.grip in bodies():
        started = time.perf_counter()
        child = _eval(sentence.args[0], view)
        spent = time.perf_counter() - started
        number = _body(sentence.grip, child.points, max(spent * 10.0, 2.0))
        if number is None:
            return _Got(None, None, ())
        return _Got(number, t, ((t, number),))
    if sentence.grip == "leaf":
        field = str(sentence.args[1]) if len(sentence.args) == 2 else "value"
        return _leaf(str(sentence.args[0]), view, field)
    if sentence.grip == "size":
        return _quantity(str(sentence.args[0].args[0]), view)
    if sentence.grip == "book":
        return _book(view)
    if sentence.grip == "entry":
        return _entry(view)
    if sentence.grip == "stop":
        return _stop(view)
    if sentence.grip == "peak":
        return _peak(view)
    if sentence.grip == "width":
        return _width(view)
    if sentence.grip == "direction":
        return _direction(view)
    if sentence.grip == "offset":
        return _offset(sentence, view)
    if sentence.grip in ("band", "beyond"):
        return _band(sentence, view)
    if sentence.grip == "plus":
        left, right = _pair(sentence, view)
        return _combine(left, right, lambda a, b: a + b)
    if sentence.grip == "product":
        left, right = _pair(sentence, view)
        return _combine(left, right, lambda a, b: a * b)
    if sentence.grip == "distance":
        left, right = _pair(sentence, view)
        return _combine(left, right, lambda a, b: abs(a - b))
    if sentence.grip == "not":
        return _not(_eval(sentence.args[0], view))
    if sentence.grip == "log":
        return _log(_eval(sentence.args[0], view))
    if sentence.grip == "root":
        return _root(_eval(sentence.args[0], view))
    if sentence.grip == "factor":
        return _factor(sentence, view)
    if sentence.grip == "shift":
        return _shift(sentence, view)
    if sentence.grip == "recur":
        return _recur(sentence, view)
    if sentence.grip == "hold":
        return _hold(sentence, view)
    if sentence.grip == "latch":
        return _latch(sentence, view)
    if sentence.grip == "step":
        return _step(sentence, view)
    if sentence.grip == "sum":
        return _sum(sentence, view)
    if sentence.grip == "first":
        return _first(sentence, view)
    if sentence.grip == "extreme":
        return _extreme(sentence, view)
    if sentence.grip == "relation":
        left, right = _pair(sentence, view)
        if sentence.args[2] == "difference":
            return _combine(left, right, lambda a, b: a - b)
        return _combine(left, right, lambda a, b: None if b == 0 else a / b)
    if sentence.grip == "time":
        return _time(sentence, view)
    if sentence.grip == "count":
        return _count(sentence, view)
    if sentence.grip == "gate":
        cond, body = _pair(sentence, view)
        return _gate(cond, body)
    raise ValueError("not a grip")


def _gate(cond: _Got, body: _Got) -> _Got:
    """At each point, a condition of zero contributes nothing."""
    flags = _points(cond)
    values = _points(body)
    if not flags or not values:
        return _Got(None, None, ())
    points: list[tuple[int, float]] = []
    for moment, flag, value in _carry(flags, values):
        if flag is None or value is None or flag == 0:
            continue
        points.append((moment, value))
    if not points:
        return _Got(None, None, ())
    at, number = points[-1]
    return _Got(number, at, tuple(points))


def _body(grip: str, points: tuple[tuple[int, float], ...], limit: float) -> float | None:
    source = bodies()[grip]
    env: dict = {"points": points, "limit": limit}
    exec(compile(source, grip, "exec"), env, env)
    body = env.get("body")
    if body is None:
        return None
    number = body(points)
    if number is None:
        return None
    return float(number)


def _quantity(stream: str, view: _View) -> _Got:
    rows = [(stamp, float(number)) for stamp, number in view.tape.sizes(stream, view.t)]
    rows.extend((message.recv_ms, float(message.size)) for message in view.extra if message.stream == stream and message.recv_ms <= view.t)
    if not rows:
        return _Got(None, None, ())
    rows.sort()
    at, number = rows[-1]
    return _Got(number, at, tuple(rows))


def _leaf(stream: str, view: _View, field: str = "value") -> _Got:
    rows = [(stamp, float(number)) for stamp, number in view.tape.series(stream, field, view.t)]
    if field == "value":
        rows.extend((message.recv_ms, float(message.value)) for message in view.extra if message.stream == stream and message.recv_ms <= view.t)
    else:
        rows.extend((message.recv_ms, float(number)) for message in view.extra if message.stream == stream and message.recv_ms <= view.t for name, number in message.columns if name == field)
    if not rows:
        return _Got(None, None, ())
    rows.sort()
    at, number = rows[-1]
    return _Got(number, at, tuple(rows))


def _book(view: _View) -> _Got:
    rows = view.tape.mids(view.t)
    if not rows:
        return _Got(None, None, ())
    at, number = rows[-1]
    return _Got(number, at, rows)


def _entry(view: _View) -> _Got:
    """The entry already named on this stamp. Unbound, the leaf is missing."""
    if view.named is None:
        return _Got(None, None, ())
    return _Got(view.named, view.t, ((view.t, view.named),))


def _stop(view: _View) -> _Got:
    """The stop already named on this stamp. Unbound, the leaf is missing."""
    if view.held is None:
        return _Got(None, None, ())
    return _Got(view.held, view.t, ((view.t, view.held),))


def _peak(view: _View) -> _Got:
    """The judged extreme. Unbound, the leaf is missing."""
    if view.peak is None:
        return _Got(None, None, ())
    return _Got(view.peak, view.t, ((view.t, view.peak),))


def _width(view: _View) -> _Got:
    """The judged near scale. Unbound, the leaf is missing."""
    if view.width is None:
        return _Got(None, None, ())
    return _Got(view.width, view.t, ((view.t, view.width),))


def _direction(view: _View) -> _Got:
    """Open run is 1 up and -1 down. The last finished turn is used only before a run starts."""
    from orion.models.cosmo.task.turn import heading

    number = heading(view.tape, view.t)
    return _Got(number, view.t, ((view.t, number),))


def _offset(sentence: Term, view: _View) -> _Got:
    """A price moved by one scale. Above adds, below subtracts."""
    price = _eval(sentence.args[0], view)
    scale = _eval(sentence.args[1], view)
    if price.number is None or scale.number is None:
        return _Got(None, None, ())
    number = price.number + scale.number if sentence.args[2] == "above" else price.number - scale.number
    return _Got(number, view.t, ((view.t, number),))


def _band(sentence: Term, view: _View) -> _Got:
    """1 when the price sits in the named band. Band is the approach. Beyond is the stop side."""
    price = _eval(sentence.args[0], view)
    center = _eval(sentence.args[1], view)
    scale = _eval(sentence.args[2], view)
    if price.number is None or center.number is None or scale.number is None or scale.number <= 0:
        return _Got(None, None, ())
    side = str(sentence.args[3])
    if sentence.grip == "band":
        held = center.number - scale.number <= price.number <= center.number if side == "below" else center.number <= price.number <= center.number + scale.number
    elif side == "above":
        held = center.number < price.number <= center.number + scale.number
    else:
        held = center.number - scale.number <= price.number < center.number
    number = 1.0 if held else 0.0
    return _Got(number, view.t, ((view.t, number),))


def _pair(sentence: Term, view: _View) -> tuple[_Got, _Got]:
    left, right = sentence.args[0], sentence.args[1]
    return _eval(left, view), _eval(right, view)


def _combine(left: _Got, right: _Got, op) -> _Got:
    left_points = _points(left)
    right_points = _points(right)
    if not left_points or not right_points:
        return _Got(None, None, ())
    points: list[tuple[int, float]] = []
    for _moment, first, second in _carry(left_points, right_points):
        if first is None or second is None:
            continue
        number = op(first, second)
        if number is None:
            continue
        points.append((_moment, number))
    if not points:
        return _Got(None, None, ())
    at, number = points[-1]
    return _Got(number, at, tuple(points))


def _points(got: _Got) -> tuple[tuple[int, float], ...]:
    if got.points:
        return got.points
    if got.number is None or got.at is None:
        return ()
    return ((got.at, got.number),)


def _carry(left: tuple[tuple[int, float], ...], right: tuple[tuple[int, float], ...]):
    """Last value of each side at every timestamp. Both series are in time. One pass."""
    i = j = 0
    last_left = last_right = None
    while i < len(left) or j < len(right):
        if j >= len(right) or (i < len(left) and left[i][0] <= right[j][0]):
            moment = left[i][0]
        else:
            moment = right[j][0]
        while i < len(left) and left[i][0] == moment:
            last_left = left[i][1]
            i += 1
        while j < len(right) and right[j][0] == moment:
            last_right = right[j][1]
            j += 1
        yield moment, last_left, last_right


def _time(sentence: Term, view: _View) -> _Got:
    t = view.t
    left = _eval(sentence.args[0], view)
    if len(sentence.args) == 1:
        if left.at is None:
            return _Got(None, None, ())
        return _Got(float(t - left.at), left.at, ())
    right = _eval(sentence.args[1], view)
    if left.at is None or right.at is None:
        return _Got(None, None, ())
    if left.at == right.at:
        return _Got(0.0, left.at, ())
    if left.at < right.at:
        return _Got(-1.0, left.at, ())
    return _Got(1.0, right.at, ())


def _count(sentence: Term, view: _View) -> _Got:
    t = view.t
    series = _eval(sentence.args[0], view)
    since = _eval(sentence.args[2], view)
    if since.at is None:
        return _Got(None, None, ())
    known = [value for at, value in series.points if at <= since.at]
    if not known:
        return _Got(None, None, ())
    threshold = known[-1]
    side = sentence.args[1]
    hits = 0
    for at, value in series.points:
        if at <= since.at or at > t:
            continue
        if side == "above" and value > threshold:
            hits += 1
        if side == "below" and value < threshold:
            hits += 1
    return _Got(float(hits), t, ())


def _not(got: _Got) -> _Got:
    points = tuple((at, 1.0 if value == 0.0 else 0.0) for at, value in _points(got))
    if not points:
        return _Got(None, None, ())
    at, number = points[-1]
    return _Got(number, at, points)


def _log(got: _Got) -> _Got:
    points = tuple((at, math.log(value)) for at, value in _points(got) if value > 0)
    if not points:
        return _Got(None, None, ())
    at, number = points[-1]
    return _Got(number, at, points)


def _root(got: _Got) -> _Got:
    points = tuple((at, math.sqrt(value)) for at, value in _points(got) if value >= 0)
    if not points:
        return _Got(None, None, ())
    at, number = points[-1]
    return _Got(number, at, points)


def _factor(sentence: Term, view: _View) -> _Got:
    weight = float(sentence.args[1])
    points = tuple((at, value * weight) for at, value in _points(_eval(sentence.args[0], view)))
    if not points:
        return _Got(None, None, ())
    at, number = points[-1]
    return _Got(number, at, points)


def _shift(sentence: Term, view: _View) -> _Got:
    steps = int(sentence.args[1])
    points = _points(_eval(sentence.args[0], view))
    if len(points) <= steps:
        return _Got(None, None, ())
    shifted = tuple((points[index][0], points[index - steps][1]) for index in range(steps, len(points)))
    at, number = shifted[-1]
    return _Got(number, at, shifted)


def _lit(points: tuple[tuple[int, float], ...]) -> set[int]:
    return {moment for moment, value in points if value != 0.0}


def _moments(*rows: tuple[tuple[int, float], ...]) -> list[int]:
    return sorted({at for points in rows for at, _ in points})


def _hold(sentence: Term, view: _View) -> _Got:
    stored: float | None = None
    points: list[tuple[int, float]] = []
    side = sentence.args[1]
    for at, value in _points(_eval(sentence.args[0], view)):
        if stored is None:
            stored = value
        elif side == "below" and value < stored:
            stored = value
        elif side == "above" and value > stored:
            stored = value
        points.append((at, stored))
    if not points or stored is None:
        return _Got(None, None, ())
    return _Got(stored, points[-1][0], tuple(points))


def _latch(sentence: Term, view: _View) -> _Got:
    started = _points(_eval(sentence.args[0], view))
    reset = _points(_eval(sentence.args[1], view))
    moments = _moments(started, reset)
    if not moments:
        return _Got(None, None, ())
    state = 0.0
    points: list[tuple[int, float]] = []
    reset_at = _lit(reset)
    started_at = _lit(started)
    for at in moments:
        if at in reset_at:
            state = 0.0
        elif at in started_at:
            state = 1.0
        points.append((at, state))
    return _Got(state, points[-1][0], tuple(points))


def _step(sentence: Term, view: _View) -> _Got:
    up = _points(_eval(sentence.args[0], view))
    reset = _points(_eval(sentence.args[1], view))
    moments = _moments(up, reset)
    if not moments:
        return _Got(None, None, ())
    start = float(sentence.args[2])
    increment = float(sentence.args[3])
    cap = float(sentence.args[4])
    state = start
    points: list[tuple[int, float]] = []
    reset_at = _lit(reset)
    up_at = _lit(up)
    for at in moments:
        if at in reset_at:
            state = start
        elif at in up_at:
            state = state + increment
            if increment > 0:
                state = min(state, cap)
            elif increment < 0:
                state = max(state, cap)
        points.append((at, state))
    return _Got(state, points[-1][0], tuple(points))


def _recur(sentence: Term, view: _View) -> _Got:
    weight = float(sentence.args[1])
    previous: float | None = None
    points: list[tuple[int, float]] = []
    for at, value in _points(_eval(sentence.args[0], view)):
        previous = value if previous is None else weight * value + (1.0 - weight) * previous
        points.append((at, previous))
    if not points or previous is None:
        return _Got(None, None, ())
    return _Got(previous, points[-1][0], tuple(points))


def _first(sentence: Term, view: _View) -> _Got:
    t = view.t
    series = _eval(sentence.args[0], view)
    since = _eval(sentence.args[1], view)
    if since.at is None:
        return _Got(None, None, ())
    for at, value in series.points:
        if since.at < at <= t:
            return _Got(float(value), at, ())
    return _Got(None, None, ())


def _sum(sentence: Term, view: _View) -> _Got:
    t = view.t
    series = _eval(sentence.args[0], view)
    since = _eval(sentence.args[1], view)
    if since.at is None:
        return _Got(None, None, ())
    total = sum(value for at, value in series.points if since.at < at <= t)
    return _Got(float(total), t, ())


def _extreme(sentence: Term, view: _View) -> _Got:
    t = view.t
    series = _eval(sentence.args[0], view)
    since = _eval(sentence.args[2], view)
    if since.at is None:
        return _Got(None, None, ())
    values = [value for at, value in series.points if since.at < at <= t]
    if not values:
        return _Got(None, None, ())
    level = max(values) if sentence.args[1] == "above" else min(values)
    return _Got(float(level), t, ())


# --- one walk, then a stamp reads a line ------------------------------------


class _Col:
    """One series. A stamp is the last line at or before it."""

    kind = "col"
    bare = False

    def __init__(self, times, values) -> None:
        self.times = np.asarray(times, dtype=np.int64)
        self.values = np.asarray(values, dtype=np.float64)
        self._hi: tuple | None = None
        self._lo: tuple | None = None
        self._flat: tuple | None = None
        self._ends: _Ends | None = None

    def read(self, stamps: list[int]) -> list[float | None]:
        idx = self._index(stamps)
        return [None if slot < 0 else float(self.values[slot]) for slot in idx]

    def moments(self, stamps: list[int]) -> np.ndarray:
        idx = self._index(stamps)
        out = np.full(len(stamps), -1, dtype=np.int64)
        good = idx >= 0
        out[good] = self.times[idx[good]]
        return out

    def _index(self, stamps: list[int]) -> np.ndarray:
        if len(self.times) == 0:
            return np.full(len(stamps), -1, dtype=np.int64)
        return np.searchsorted(self.times, np.asarray(stamps, dtype=np.int64), side="right") - 1

    def high(self):
        if self._hi is None:
            self._hi = _sparse(self.values, "max")
        return self._hi

    def low(self):
        if self._lo is None:
            self._lo = _sparse(self.values, "min")
        return self._lo

    def ends(self) -> _Ends:
        """Last value at each timestamp. The carry keeps that one."""
        if self._ends is None:
            if len(self.times) == 0:
                self._ends = _Ends(np.empty(0, np.int64), np.empty(0, np.float64))
            else:
                keep = np.ones(len(self.times), dtype=bool)
                keep[:-1] = self.times[1:] != self.times[:-1]
                self._ends = _Ends(self.times[keep], self.values[keep])
        return self._ends


class _Ends:
    def __init__(self, times, values) -> None:
        self.times = times
        self.values = values
        self.tree: _Range | None = None
        self._hi: tuple | None = None
        self._lo: tuple | None = None

    def range(self) -> _Range:
        if self.tree is None:
            self.tree = _Range(self.values)
        return self.tree

    def high(self):
        if self._hi is None:
            self._hi = _sparse(self.values, "max")
        return self._hi

    def low(self):
        if self._lo is None:
            self._lo = _sparse(self.values, "min")
        return self._lo


class _Num:
    """One number per stamp. ``bare`` lines are invisible to a window."""

    kind = "num"

    def __init__(self, read, moments, bare: bool) -> None:
        self._read = read
        self._moments = moments
        self.bare = bare

    def read(self, stamps: list[int]) -> list[float | None]:
        return self._read(stamps)

    def moments(self, stamps: list[int]) -> np.ndarray:
        return self._moments(stamps)


class _Slow:
    """The same walk as ``at``, once per stamp. The sentence has no single series."""

    kind = "slow"

    def __init__(self, sentence: Term, tape: Tape) -> None:
        self.sentence = sentence
        self.tape = tape

    def read(self, stamps: list[int]) -> list[float | None]:
        return [at(self.sentence, self.tape, int(stamp)) for stamp in stamps]


def _compile(sentence: Term, tape: Tape, horizon: int):
    if sentence.grip in abbreviations():
        return _compile(parse(abbreviations()[sentence.grip]), tape, horizon)
    if sentence.grip in bodies():
        return _Slow(sentence, tape)
    return _build(sentence, tape, horizon, sentence, tape)


def _build(sentence: Term, tape: Tape, horizon: int, root: Term, whole: Tape):
    grip = sentence.grip
    if grip == "leaf":
        field = str(sentence.args[1]) if len(sentence.args) == 2 else "value"
        return _stream(tape, str(sentence.args[0]), field, horizon)
    if grip == "size":
        return _stream(tape, str(sentence.args[0].args[0]), "size", horizon)
    if grip == "book":
        times, column = tape.mid_column()
        end = int(np.searchsorted(times, np.int64(horizon), side="right")) if len(times) else 0
        return _Col(times[:end], column[:end])
    if grip in ("plus", "product", "distance", "relation"):
        return _combine_node(sentence, tape, horizon, root, whole)
    if grip in ("not", "log", "root", "factor"):
        return _map_node(sentence, tape, horizon, root, whole)
    if grip in ("shift", "recur", "hold"):
        return _fold_node(sentence, tape, horizon, root, whole)
    if grip in ("latch", "step"):
        return _state_node(sentence, tape, horizon, root, whole)
    if grip == "gate":
        return _gate_node(sentence, tape, horizon, root, whole)
    if grip == "time":
        return _time_node(sentence, tape, horizon, root, whole)
    if grip in ("sum", "count", "extreme", "first"):
        return _window_node(sentence, tape, horizon, root, whole)
    return _Slow(root, whole)


def _cut(times: np.ndarray, column: np.ndarray, horizon: int) -> _Col:
    if len(times) == 0:
        return _Col(times, column)
    end = int(np.searchsorted(times, np.int64(horizon), side="right"))
    return _Col(times[:end], column[:end])


def _stream(tape: Tape, stream: str, field: str, horizon: int) -> _Col:
    return _cut(*tape.column(field, stream), horizon)


def _slow(root, whole) -> _Slow:
    return _Slow(root, whole)


def _child(sentence: Term, index: int, tape, horizon, root, whole):
    return _build(sentence.args[index], tape, horizon, root, whole)


def _combine_node(sentence: Term, tape, horizon, root, whole):
    left = _child(sentence, 0, tape, horizon, root, whole)
    right = _child(sentence, 1, tape, horizon, root, whole)
    name = sentence.args[2] if sentence.grip == "relation" else sentence.grip
    if left.kind == "slow" or right.kind == "slow":
        return _slow(root, whole)
    if left.kind == "col" and right.kind == "col":
        return _merged(left, right, name)
    if left.kind == "num" and right.kind == "num":
        return _two_numbers(left, right, name)
    if left.kind == "col" and right.kind == "num":
        return _Over(left, right, name, True)
    if left.kind == "num" and right.kind == "col":
        return _Over(right, left, name, False)
    return _slow(root, whole)


def _op(name: str):
    if name == "plus":
        return lambda a, b: a + b
    if name == "product":
        return lambda a, b: a * b
    if name == "distance":
        return lambda a, b: abs(a - b)
    if name == "difference":
        return lambda a, b: a - b
    return lambda a, b: None if b == 0 else a / b


def _merged(left: _Col, right: _Col, name: str) -> _Col:
    times, values = _carry_columns(left.times, left.values, right.times, right.values, name)
    return _Col(times, values)


def _carry_columns(lt, lv, rt, rv, name: str):
    """One block. At a shared time the last value of each side stands."""
    if len(lt) == 0 or len(rt) == 0:
        return np.empty(0, np.int64), np.empty(0, np.float64)
    times = np.union1d(lt, rt)
    left_at = np.searchsorted(lt, times, side="right") - 1
    right_at = np.searchsorted(rt, times, side="right") - 1
    ready = (left_at >= 0) & (right_at >= 0)
    times = times[ready]
    left = lv[left_at[ready]]
    right = rv[right_at[ready]]
    if name == "gate":
        keep = left != 0.0
        return times[keep], right[keep]
    if name == "ratio":
        keep = right != 0.0
        return times[keep], left[keep] / right[keep]
    if name == "plus":
        return times, left + right
    if name == "product":
        return times, left * right
    if name == "distance":
        return times, np.abs(left - right)
    return times, left - right


def _two_numbers(left: _Num, right: _Num, name: str) -> _Num:
    op = _op(name)

    def read(stamps: list[int]) -> list[float | None]:
        a = left.read(stamps)
        b = right.read(stamps)
        am = left.moments(stamps)
        bm = right.moments(stamps)
        out: list[float | None] = []
        for x, y, p, q in zip(a, b, am, bm):
            if x is None or y is None or p < 0 or q < 0:
                out.append(None)
                continue
            number = op(x, y)
            out.append(None if number is None else float(number))
        return out

    def moments(stamps: list[int]) -> np.ndarray:
        am = left.moments(stamps)
        bm = right.moments(stamps)
        out = np.maximum(am, bm)
        out[(am < 0) | (bm < 0)] = -1
        return out

    return _Num(read, moments, bare=False)


class _Over:
    """A series combined with one number that is fixed for the stamp."""

    kind = "over"

    def __init__(self, series: _Col, other: _Num, name: str, series_left: bool) -> None:
        self.series = series
        self.other = other
        self.name = name
        self.series_left = series_left
        self.bare = False

    def read(self, stamps: list[int]) -> list[float | None]:
        values = self.series.read(stamps)
        other = self.other.read(stamps)
        op = _op(self.name)
        out: list[float | None] = []
        for left, right in zip(values, other):
            if left is None or right is None:
                out.append(None)
                continue
            number = op(left, right) if self.series_left else op(right, left)
            out.append(None if number is None else float(number))
        return out

    def moments(self, stamps: list[int]) -> np.ndarray:
        series_at = self.series.moments(stamps)
        other_at = self.other.moments(stamps)
        out = np.maximum(series_at, other_at)
        missing = (series_at < 0) | (other_at < 0)
        # A side that has not started yet leaves the carry empty.
        out[missing] = -1
        return out


def _map_node(sentence: Term, tape, horizon, root, whole):
    child = _child(sentence, 0, tape, horizon, root, whole)
    if child.kind == "slow":
        return child if child.sentence is root else _slow(root, whole)
    if child.kind == "col":
        return _map_column(child, sentence)
    if child.kind == "num":
        return _map_number(child, sentence)
    if child.kind == "over" and sentence.grip == "not":
        return _map_number(_Num(child.read, child.moments, bare=False), sentence)
    return _slow(root, whole)


def _map_column(child: _Col, sentence: Term) -> _Col:
    times, values = child.times, child.values
    if sentence.grip == "not":
        return _Col(times, np.where(values == 0.0, 1.0, 0.0))
    if sentence.grip == "log":
        keep = values > 0
        return _Col(times[keep], np.log(values[keep]))
    if sentence.grip == "root":
        keep = values >= 0
        return _Col(times[keep], np.sqrt(values[keep]))
    weight = float(sentence.args[1])
    return _Col(times, values * weight)


def _map_number(child: _Num, sentence: Term) -> _Num:
    def read(stamps: list[int]) -> list[float | None]:
        out: list[float | None] = []
        for value in child.read(stamps):
            out.append(_map_one(sentence, value))
        return out

    return _Num(read, child.moments, bare=False)


def _map_one(sentence: Term, value: float | None) -> float | None:
    if value is None:
        return None
    if sentence.grip == "not":
        return 1.0 if value == 0.0 else 0.0
    if sentence.grip == "log":
        return None if value <= 0 else float(math.log(value))
    if sentence.grip == "root":
        return None if value < 0 else float(math.sqrt(value))
    return float(value * float(sentence.args[1]))


def _fold_node(sentence: Term, tape, horizon, root, whole):
    child = _child(sentence, 0, tape, horizon, root, whole)
    if sentence.grip == "hold":
        return _hold_node(child, str(sentence.args[1]), root, whole)
    if child.kind != "col":
        return _slow(root, whole)
    if sentence.grip == "shift":
        steps = int(float(sentence.args[1]))
        if len(child.times) <= steps:
            return _Col(np.empty(0, np.int64), np.empty(0, np.float64))
        return _Col(child.times[steps:], child.values[:-steps])
    weight = float(sentence.args[1])
    values = child.values
    if len(values) == 0:
        return _Col(child.times, values)
    out = np.empty_like(values)
    previous = float(values[0])
    out[0] = previous
    for index in range(1, len(values)):
        previous = weight * float(values[index]) + (1.0 - weight) * previous
        out[index] = previous
    return _Col(child.times, out)


def _hold_node(child, side: str, root, whole):
    if child.kind == "col":
        if len(child.values) == 0:
            return _Col(child.times, child.values)
        folded = np.maximum.accumulate(child.values) if side == "above" else np.minimum.accumulate(child.values)
        return _Col(child.times, folded)
    if child.kind == "num":
        return _Num(child.read, child.moments, bare=False)
    if child.kind == "over":
        return _hold_over(child, side, root, whole)
    return _slow(root, whole)


def _hold_over(child: _Over, side: str, root, whole):
    if child.name not in ("plus", "difference", "product"):
        return _slow(root, whole)

    def read(stamps: list[int]) -> list[float | None]:
        other = child.other.read(stamps)
        moments = child.other.moments(stamps)
        out: list[float | None] = []
        for stamp, add, moment in zip(stamps, other, moments):
            if add is None or moment < 0:
                out.append(None)
                continue
            level = _span_level(child.series, int(moment), int(stamp), "max" if side == "above" else "min")
            if level is None:
                out.append(None)
                continue
            out.append(_hold_level(child, side, level, float(add), int(moment), int(stamp)))
        return out

    def moments(stamps: list[int]) -> np.ndarray:
        return _over_point_moments(child, stamps)

    return _Num(read, moments, bare=False)


def _hold_level(child: _Over, side: str, level: float, add: float, moment: int, stamp: int) -> float | None:
    if child.name == "plus":
        base = level if child.series_left else None
        if child.series_left:
            return float(level + add)
        # number + series. The extreme of a constant plus the series is the series extreme.
        other_level = _span_level(child.series, moment, stamp, "max" if side == "above" else "min")
        return None if other_level is None else float(add + other_level)
    if child.name == "difference":
        if child.series_left:
            return float(level - add)
        flipped = "min" if side == "above" else "max"
        other_level = _span_level(child.series, moment, stamp, flipped)
        return None if other_level is None else float(add - other_level)
    if add == 0.0:
        return 0.0
    if child.series_left:
        if add > 0:
            return float(level * add)
        flipped = "min" if side == "above" else "max"
        other_level = _span_level(child.series, moment, stamp, flipped)
        return None if other_level is None else float(other_level * add)
    if add == 0.0:
        return 0.0
    # product(number, series) is the same product.
    if add > 0:
        return float(add * level)
    flipped = "min" if side == "above" else "max"
    other_level = _span_level(child.series, moment, stamp, flipped)
    return None if other_level is None else float(add * other_level)


def _span_level(series: _Col, moment: int, stamp: int, how: str) -> float | None:
    """Extreme of the carried lines. One timestamp keeps its last value."""
    ends = series.ends()
    if len(ends.times) == 0 or stamp < moment:
        return None
    hi = int(np.searchsorted(ends.times, np.int64(stamp), side="right"))
    start = int(np.searchsorted(ends.times, np.int64(moment), side="right")) - 1
    if start < 0:
        start = int(np.searchsorted(ends.times, np.int64(moment), side="right"))
    if start >= hi:
        return None
    levels = ends.high() if how == "max" else ends.low()
    return float(_rq(levels, start, hi, how))


def _over_point_moments(child: _Over, stamps: list[int]) -> np.ndarray:
    """Time of the last carried line. Empty when either side has not started."""
    return child.moments(stamps)


def _state_node(sentence: Term, tape, horizon, root, whole):
    left = _child(sentence, 0, tape, horizon, root, whole)
    right = _child(sentence, 1, tape, horizon, root, whole)
    if left.kind == "col" and right.kind == "col":
        if sentence.grip == "latch":
            return _latch_column(left, right)
        return _step_column(left, right, sentence)
    if sentence.grip == "latch":
        return _latch_mixed(left, right, root, whole)
    return _slow(root, whole)


def _lit_times(column: _Col) -> np.ndarray:
    if len(column.times) == 0:
        return np.empty(0, dtype=np.int64)
    hit = column.values != 0.0
    if not np.any(hit):
        return np.empty(0, dtype=np.int64)
    return np.unique(column.times[hit])


def _latch_column(start: _Col, reset: _Col) -> _Col:
    moments = np.union1d(start.times, reset.times)
    if len(moments) == 0:
        return _Col(moments, np.empty(0, np.float64))
    reset_at = _last_lit(moments, _lit_times(reset))
    start_at = _last_lit(moments, _lit_times(start))
    values = np.where(reset_at >= start_at, 0.0, 1.0)
    return _Col(moments, values)


def _last_lit(moments: np.ndarray, lit: np.ndarray) -> np.ndarray:
    found = np.full(len(moments), -1, dtype=np.int64)
    if len(lit) == 0:
        return found
    slot = np.searchsorted(lit, moments, side="right") - 1
    good = slot >= 0
    found[good] = lit[slot[good]]
    return found


def _step_column(up: _Col, reset: _Col, sentence: Term) -> _Col:
    moments = np.union1d(up.times, reset.times)
    if len(moments) == 0:
        return _Col(moments, np.empty(0, np.float64))
    start = float(sentence.args[2])
    increment = float(sentence.args[3])
    cap = float(sentence.args[4])
    reset_at = set(int(item) for item in _lit_times(reset))
    up_at = set(int(item) for item in _lit_times(up))
    state = start
    values = np.empty(len(moments), dtype=np.float64)
    for index, moment in enumerate(moments):
        mark = int(moment)
        if mark in reset_at:
            state = start
        elif mark in up_at:
            state = state + increment
            if increment > 0:
                state = min(state, cap)
            elif increment < 0:
                state = max(state, cap)
        values[index] = state
    return _Col(moments, values)


def _latch_mixed(left, right, root, whole):
    if left.kind == "slow" or right.kind == "slow" or left.kind == "over" or right.kind == "over":
        return _slow(root, whole)
    start_lit = _lit_times(left) if left.kind == "col" else None
    reset_lit = _lit_times(right) if right.kind == "col" else None
    start_num = left if left.kind == "num" else None
    reset_num = right if right.kind == "num" else None
    start_col = left if left.kind == "col" else None
    reset_col = right if right.kind == "col" else None

    def read(stamps: list[int]) -> list[float | None]:
        start_m = start_num.moments(stamps) if start_num is not None else None
        reset_m = reset_num.moments(stamps) if reset_num is not None else None
        start_v = start_num.read(stamps) if start_num is not None else None
        reset_v = reset_num.read(stamps) if reset_num is not None else None
        start_has = start_col.moments(stamps) if start_col is not None else None
        reset_has = reset_col.moments(stamps) if reset_col is not None else None
        out: list[float | None] = []
        for index, stamp in enumerate(stamps):
            mark = int(stamp)
            present = False
            last_reset = -1
            last_start = -1
            if start_has is not None and int(start_has[index]) >= 0:
                present = True
                slot = int(np.searchsorted(start_lit, np.int64(mark), side="right")) - 1
                if slot >= 0:
                    last_start = int(start_lit[slot])
            if reset_has is not None and int(reset_has[index]) >= 0:
                present = True
                slot = int(np.searchsorted(reset_lit, np.int64(mark), side="right")) - 1
                if slot >= 0:
                    last_reset = int(reset_lit[slot])
            if start_m is not None and int(start_m[index]) >= 0 and int(start_m[index]) <= mark and start_v[index] is not None:
                present = True
                if start_v[index] != 0.0 and int(start_m[index]) >= last_start:
                    last_start = int(start_m[index])
            if reset_m is not None and int(reset_m[index]) >= 0 and int(reset_m[index]) <= mark and reset_v[index] is not None:
                present = True
                if reset_v[index] != 0.0 and int(reset_m[index]) >= last_reset:
                    last_reset = int(reset_m[index])
            if not present:
                out.append(None)
            elif last_reset < 0 and last_start < 0:
                out.append(0.0)
            elif last_reset >= last_start:
                out.append(0.0)
            else:
                out.append(1.0)
        return out

    def moments(stamps: list[int]) -> np.ndarray:
        # The latch line exists at the latest input line. Callers that need the
        # number use ``read``; the moment is the later input that has arrived.
        parts = []
        if start_col is not None:
            parts.append(start_col.moments(stamps))
        if reset_col is not None:
            parts.append(reset_col.moments(stamps))
        if start_num is not None:
            parts.append(start_num.moments(stamps))
        if reset_num is not None:
            parts.append(reset_num.moments(stamps))
        out = parts[0]
        for part in parts[1:]:
            out = np.maximum(out, part)
        return out

    return _Num(read, moments, bare=False)


def _gate_node(sentence: Term, tape, horizon, root, whole):
    cond = _child(sentence, 0, tape, horizon, root, whole)
    body = _child(sentence, 1, tape, horizon, root, whole)
    if cond.kind == "col" and body.kind == "col":
        times, values = _carry_columns(cond.times, cond.values, body.times, body.values, "gate")
        return _Col(times, values)
    if cond.kind == "num" and body.kind == "col":
        return _gate_number_column(cond, body)
    if cond.kind == "col" and body.kind == "num":
        return _gate_column_number(cond, body)
    if cond.kind == "num" and body.kind == "num":
        return _gate_numbers(cond, body)
    if cond.kind == "over" and body.kind == "col":
        return _gate_over_column(cond, body, root, whole)
    return _slow(root, whole)


def _gate_number_column(cond: _Num, body: _Col) -> _Num:
    def read(stamps: list[int]) -> list[float | None]:
        flags = cond.read(stamps)
        values = body.read(stamps)
        return [None if flag is None or flag == 0.0 or value is None else value for flag, value in zip(flags, values)]

    def moments(stamps: list[int]) -> np.ndarray:
        flags = cond.read(stamps)
        body_at = body.moments(stamps)
        cond_at = cond.moments(stamps)
        out = np.maximum(body_at, cond_at)
        for index, flag in enumerate(flags):
            if flag is None or flag == 0.0 or body_at[index] < 0 or cond_at[index] < 0:
                out[index] = -1
        return out

    return _Num(read, moments, bare=False)


def _gate_column_number(cond: _Col, body: _Num) -> _Num:
    lit = cond.ends()

    def read(stamps: list[int]) -> list[float | None]:
        values = body.read(stamps)
        moments = body.moments(stamps)
        out: list[float | None] = []
        for value, moment, stamp in zip(values, moments, stamps):
            if value is None or int(moment) < 0:
                out.append(None)
                continue
            if _flag_alive(lit, int(moment), int(stamp)):
                out.append(value)
            else:
                out.append(None)
        return out

    def moments(stamps: list[int]) -> np.ndarray:
        got = read(stamps)
        body_at = body.moments(stamps)
        out = body_at.copy()
        for index, value in enumerate(got):
            if value is None:
                out[index] = -1
        return out

    return _Num(read, moments, bare=False)


def _gate_numbers(cond: _Num, body: _Num) -> _Num:
    def read(stamps: list[int]) -> list[float | None]:
        flags = cond.read(stamps)
        values = body.read(stamps)
        flag_at = cond.moments(stamps)
        body_at = body.moments(stamps)
        out: list[float | None] = []
        for flag, value, left, right in zip(flags, values, flag_at, body_at):
            if flag is None or value is None or int(left) < 0 or int(right) < 0 or flag == 0.0:
                out.append(None)
            else:
                out.append(value)
        return out

    def moments(stamps: list[int]) -> np.ndarray:
        flags = cond.read(stamps)
        flag_at = cond.moments(stamps)
        body_at = body.moments(stamps)
        out = np.maximum(flag_at, body_at)
        for index, flag in enumerate(flags):
            if flag is None or flag == 0.0 or flag_at[index] < 0 or body_at[index] < 0:
                out[index] = -1
        return out

    return _Num(read, moments, bare=False)


def _flag_alive(ends: _Ends, moment: int, stamp: int) -> bool:
    """True when the carried condition is nonzero somewhere the body is known."""
    if len(ends.times) == 0 or stamp < moment:
        return False
    hi = int(np.searchsorted(ends.times, np.int64(stamp), side="right"))
    start = int(np.searchsorted(ends.times, np.int64(moment), side="right")) - 1
    if start < 0:
        start = int(np.searchsorted(ends.times, np.int64(moment), side="right"))
    if start >= hi:
        return False
    slot = ends.range().rightmost_ne(start, hi, 0.0)
    return slot >= 0


def _gate_over_column(cond: _Over, body: _Col, root, whole):
    if cond.name not in ("plus", "difference", "distance", "product", "ratio"):
        return _slow(root, whole)
    ends = cond.series.ends()

    def read(stamps: list[int]) -> list[float | None]:
        other = cond.other.read(stamps)
        moments = cond.other.moments(stamps)
        out: list[float | None] = []
        for stamp, add, moment in zip(stamps, other, moments):
            if add is None or int(moment) < 0:
                out.append(None)
                continue
            out.append(_gate_over_value(cond, ends, body, float(add), int(moment), int(stamp)))
        return out

    return _Num(read, lambda stamps: body.moments(stamps), bare=False)


def _quiet_target(name: str, series_left: bool, add: float) -> tuple[bool, float]:
    """A line is quiet when its value equals the target. ``True`` means every line is quiet."""
    if name == "product":
        return add == 0.0, 0.0
    if name == "ratio":
        if series_left:
            return add == 0.0, 0.0
        return add == 0.0, 0.0
    if name == "plus":
        return False, -add
    return False, add


def _gate_over_value(cond: _Over, ends: _Ends, body: _Col, add: float, moment: int, stamp: int) -> float | None:
    if len(ends.times) == 0 or len(body.times) == 0:
        return None
    hi = int(np.searchsorted(ends.times, np.int64(stamp), side="right"))
    start = int(np.searchsorted(ends.times, np.int64(moment), side="right")) - 1
    if start < 0:
        start = int(np.searchsorted(ends.times, np.int64(moment), side="right"))
    if start >= hi:
        return None
    killed, target = _quiet_target(cond.name, cond.series_left, add)
    if killed:
        return None
    slot = ends.range().rightmost_ne(start, hi, target)
    if slot < 0:
        return None
    if slot + 1 < hi:
        end = int(ends.times[slot + 1]) - 1
    else:
        end = stamp
    if end < moment and int(ends.times[slot]) < moment:
        end = stamp if slot == start else end
    body_at = int(np.searchsorted(body.times, np.int64(end), side="right")) - 1
    if body_at < 0:
        return None
    # The body has to be known at or before the last live flag.
    if int(body.times[body_at]) > end:
        return None
    return float(body.values[body_at])


def _time_node(sentence: Term, tape, horizon, root, whole):
    left = _child(sentence, 0, tape, horizon, root, whole)
    if left.kind == "slow":
        return _slow(root, whole)
    if len(sentence.args) == 1:
        def read(stamps: list[int]) -> list[float | None]:
            moments = left.moments(stamps)
            return [None if int(moment) < 0 else float(int(stamp) - int(moment)) for stamp, moment in zip(stamps, moments)]

        return _Num(read, left.moments, bare=True)
    right = _child(sentence, 1, tape, horizon, root, whole)
    if right.kind == "slow":
        return _slow(root, whole)

    def read(stamps: list[int]) -> list[float | None]:
        left_at = left.moments(stamps)
        right_at = right.moments(stamps)
        out: list[float | None] = []
        for first, second in zip(left_at, right_at):
            if int(first) < 0 or int(second) < 0:
                out.append(None)
            elif int(first) == int(second):
                out.append(0.0)
            elif int(first) < int(second):
                out.append(-1.0)
            else:
                out.append(1.0)
        return out

    def moments(stamps: list[int]) -> np.ndarray:
        left_at = left.moments(stamps)
        right_at = right.moments(stamps)
        out = np.minimum(np.where(left_at < 0, np.iinfo(np.int64).max, left_at), np.where(right_at < 0, np.iinfo(np.int64).max, right_at))
        out[(left_at < 0) | (right_at < 0)] = -1
        # minimum of the two real times. Where one side is missing, the sentinal must not leak.
        return out.astype(np.int64)

    return _Num(read, moments, bare=True)


def _window_node(sentence: Term, tape, horizon, root, whole):
    body = _child(sentence, 0, tape, horizon, root, whole)
    clock = _child(sentence, 2 if sentence.grip in ("count", "extreme") else 1, tape, horizon, root, whole)
    if body.kind == "slow" or clock.kind == "slow":
        return _slow(root, whole)
    side = str(sentence.args[1]) if sentence.grip in ("count", "extreme") else ""
    if body.kind == "over":
        return _window_over(sentence.grip, body, clock, side)
    if body.kind == "col":
        return _window_column(sentence.grip, body, clock, side)
    return _window_number(sentence.grip, body, clock, side)


def _window_over(grip: str, body: _Over, clock, side: str) -> _Num:
    """A window over a column and one number fixed at the stamp. The column is not rebuilt."""
    ends = body.series.ends()
    times, values = ends.times, ends.values

    def read(stamps: list[int]) -> list[float | None]:
        since = clock.moments(stamps)
        other = body.other.read(stamps)
        moment = body.other.moments(stamps)
        out: list[float | None] = []
        for stamp, origin, add, at in zip(stamps, since, other, moment):
            if int(origin) < 0:
                out.append(None)
                continue
            number = None if add is None else float(add)
            out.append(_over_window(grip, times, values, body.name, body.series_left, side, int(origin), int(stamp), number, int(at)))
        return out

    def moments(stamps: list[int]) -> np.ndarray:
        got = read(stamps)
        if grip == "first":
            return _over_first_at(times, values, body, clock, stamps)
        out = np.asarray(stamps, dtype=np.int64)
        for index, value in enumerate(got):
            if value is None:
                out[index] = -1
        return out

    return _Num(read, moments, bare=True)


def _over_window(grip: str, times, values, name: str, series_left: bool, side: str, origin: int, stamp: int, add: float | None, moment: int) -> float | None:
    if add is None or moment < 0:
        return 0.0 if grip == "sum" else None
    lo, hi, synthetic, asof = _over_bounds(times, origin, stamp, moment)
    painted = _paint_values(name, series_left, values[lo:hi], add) if lo < hi else np.empty(0, np.float64)
    extra = _paint_one(name, series_left, float(values[asof]), add) if synthetic else None
    if grip == "sum":
        total = float(np.nansum(painted))
        return total if extra is None else total + extra
    if grip == "first":
        if extra is not None:
            return extra
        finite = np.flatnonzero(np.isfinite(painted))
        if len(finite) == 0:
            return None
        return float(painted[int(finite[0])])
    if grip == "extreme":
        finite = painted[np.isfinite(painted)] if len(painted) else painted
        if extra is not None:
            finite = np.append(finite, extra)
        if len(finite) == 0:
            return None
        return float(finite.max() if side == "above" else finite.min())
    threshold = _over_known(times, values, name, series_left, origin, moment, add)
    if threshold is None:
        return None
    if side == "above":
        hits = int(np.count_nonzero(painted > threshold))
    else:
        hits = int(np.count_nonzero(painted < threshold))
    if extra is not None and ((side == "above" and extra > threshold) or (side == "below" and extra < threshold)):
        hits += 1
    return float(hits)


def _over_bounds(times, origin: int, stamp: int, moment: int):
    if len(times) == 0:
        return 0, 0, False, -1
    hi = int(np.searchsorted(times, np.int64(stamp), side="right"))
    lo = max(int(np.searchsorted(times, np.int64(origin), side="right")), int(np.searchsorted(times, np.int64(moment), side="left")))
    if lo > hi:
        lo = hi
    asof = int(np.searchsorted(times, np.int64(moment), side="right")) - 1
    on_column = asof >= 0 and int(times[asof]) == moment
    synthetic = (not on_column) and asof >= 0 and origin < moment <= stamp
    return lo, hi, synthetic, asof


def _over_known(times, values, name: str, series_left: bool, origin: int, moment: int, add: float) -> float | None:
    """The last combined point at or before the clock. The number is the one frozen at the stamp."""
    if moment > origin or len(times) == 0:
        return None
    hi = int(np.searchsorted(times, np.int64(origin), side="right"))
    lo = int(np.searchsorted(times, np.int64(moment), side="left"))
    if lo < hi:
        painted = _paint_values(name, series_left, values[lo:hi], add)
        finite = np.flatnonzero(np.isfinite(painted))
        if len(finite):
            return float(painted[int(finite[-1])])
    asof = int(np.searchsorted(times, np.int64(moment), side="right")) - 1
    if asof < 0 or int(times[asof]) == moment:
        return None
    return _paint_one(name, series_left, float(values[asof]), add)


def _over_first_at(times, values, body: _Over, clock, stamps: list[int]) -> np.ndarray:
    since = clock.moments(stamps)
    other = body.other.read(stamps)
    moment = body.other.moments(stamps)
    out = np.full(len(stamps), -1, dtype=np.int64)
    for index, (stamp, origin, add, at) in enumerate(zip(stamps, since, other, moment)):
        if int(origin) < 0 or add is None or int(at) < 0:
            continue
        lo, hi, synthetic, asof = _over_bounds(times, int(origin), int(stamp), int(at))
        if synthetic and _paint_one(body.name, body.series_left, float(values[asof]), float(add)) is not None:
            out[index] = int(at)
            continue
        if lo >= hi:
            continue
        painted = _paint_values(body.name, body.series_left, values[lo:hi], float(add))
        finite = np.flatnonzero(np.isfinite(painted))
        if len(finite):
            out[index] = int(times[lo + int(finite[0])])
    return out


def _paint_values(name: str, series_left: bool, column, add: float) -> np.ndarray:
    column = np.asarray(column, dtype=np.float64)
    if series_left:
        left, right = column, np.float64(add)
    else:
        left, right = np.float64(add), column
    if name == "plus":
        return np.asarray(left + right, dtype=np.float64)
    if name == "difference":
        return np.asarray(left - right, dtype=np.float64)
    if name == "product":
        return np.asarray(left * right, dtype=np.float64)
    if name == "distance":
        return np.abs(np.asarray(left - right, dtype=np.float64))
    if np.ndim(right) == 0:
        if float(right) == 0.0:
            return np.full(column.shape, np.nan)
        return np.asarray(left / right, dtype=np.float64)
    out = np.full(column.shape, np.nan, dtype=np.float64)
    np.divide(left, right, out=out, where=right != 0)
    return out


def _paint_one(name: str, series_left: bool, value: float, add: float) -> float | None:
    number = float(_paint_values(name, series_left, np.asarray([value]), add)[0])
    if math.isnan(number):
        return None
    return number


def _window_column(grip: str, body: _Col, clock, side: str) -> _Num:
    def moments(stamps: list[int]) -> np.ndarray:
        got = read(stamps)
        if grip == "first":
            return _first_moments(body, clock, stamps)
        out = np.asarray(stamps, dtype=np.int64)
        for index, value in enumerate(got):
            if value is None:
                out[index] = -1
        return out

    def read(stamps: list[int]) -> list[float | None]:
        since = clock.moments(stamps)
        out: list[float | None] = []
        for stamp, origin in zip(stamps, since):
            if int(origin) < 0:
                out.append(None)
                continue
            out.append(_window_value(grip, body, side, int(origin), int(stamp)))
        return out

    return _Num(read, moments, bare=True)


def _window_value(grip: str, body: _Col, side: str, origin: int, stamp: int) -> float | None:
    if grip == "sum":
        if len(body.times) == 0:
            return 0.0
        lo = int(np.searchsorted(body.times, np.int64(origin), side="right"))
        hi = int(np.searchsorted(body.times, np.int64(stamp), side="right"))
        if lo >= hi:
            return 0.0
        return float(np.sum(body.values[lo:hi]))
    if grip == "first":
        if len(body.times) == 0:
            return None
        lo = int(np.searchsorted(body.times, np.int64(origin), side="right"))
        hi = int(np.searchsorted(body.times, np.int64(stamp), side="right"))
        if lo >= hi:
            return None
        return float(body.values[lo])
    if grip == "extreme":
        level = _open_level(body, origin, stamp, "max" if side == "above" else "min")
        return None if level is None else float(level)
    return _count_value(body, side, origin, stamp)


def _open_level(body: _Col, origin: int, stamp: int, how: str) -> float | None:
    """Min or max strictly after ``origin`` and at or before ``stamp``."""
    if len(body.times) == 0:
        return None
    lo = int(np.searchsorted(body.times, np.int64(origin), side="right"))
    hi = int(np.searchsorted(body.times, np.int64(stamp), side="right"))
    if lo >= hi:
        return None
    levels = body.high() if how == "max" else body.low()
    return float(_rq(levels, lo, hi, how))


def _count_value(body: _Col, side: str, origin: int, stamp: int) -> float | None:
    if len(body.times) == 0:
        return None
    known = int(np.searchsorted(body.times, np.int64(origin), side="right")) - 1
    if known < 0:
        return None
    threshold = float(body.values[known])
    lo = known + 1
    hi = int(np.searchsorted(body.times, np.int64(stamp), side="right"))
    if lo >= hi:
        return 0.0
    window = body.values[lo:hi]
    if side == "above":
        return float(np.count_nonzero(window > threshold))
    return float(np.count_nonzero(window < threshold))


def _first_moments(body: _Col, clock, stamps: list[int]) -> np.ndarray:
    since = clock.moments(stamps)
    out = np.full(len(stamps), -1, dtype=np.int64)
    for index, (stamp, origin) in enumerate(zip(stamps, since)):
        if int(origin) < 0 or len(body.times) == 0:
            continue
        lo = int(np.searchsorted(body.times, np.int64(origin), side="right"))
        hi = int(np.searchsorted(body.times, np.int64(stamp), side="right"))
        if lo < hi:
            out[index] = int(body.times[lo])
    return out


def _window_number(grip: str, body: _Num, clock, side: str) -> _Num:
    """A window over one synthetic line. A bare number has no line for a window."""

    def read(stamps: list[int]) -> list[float | None]:
        if body.bare:
            if grip == "sum":
                since = clock.moments(stamps)
                return [0.0 if int(origin) >= 0 else None for origin in since]
            return [None] * len(stamps)
        since = clock.moments(stamps)
        values = body.read(stamps)
        moments = body.moments(stamps)
        out: list[float | None] = []
        for origin, value, moment, stamp in zip(since, values, moments, stamps):
            if grip == "count":
                # One line has no earlier self. It can set the threshold, and then nothing is after it.
                if int(origin) < 0 or value is None or int(moment) < 0 or int(moment) > int(origin):
                    out.append(None)
                else:
                    out.append(0.0)
                continue
            if int(origin) < 0 or value is None or int(moment) < 0:
                out.append(None if grip != "sum" else (0.0 if int(origin) >= 0 else None))
                continue
            if not (int(origin) < int(moment) <= int(stamp)):
                out.append(0.0 if grip == "sum" else None)
                continue
            out.append(float(value))
        return out

    def moments(stamps: list[int]) -> np.ndarray:
        got = read(stamps)
        if grip == "first" and not body.bare:
            body_at = body.moments(stamps)
            out = body_at.copy()
            for index, value in enumerate(got):
                if value is None:
                    out[index] = -1
            return out
        out = np.asarray(stamps, dtype=np.int64)
        for index, value in enumerate(got):
            if value is None:
                out[index] = -1
        return out

    return _Num(read, moments, bare=True)


def _sparse(values: np.ndarray, how: str):
    levels = [values]
    k = 1
    n = len(values)
    while (1 << k) <= n:
        span = 1 << (k - 1)
        prev = levels[-1]
        width = n - (1 << k) + 1
        left = prev[:width]
        right = prev[span:span + width]
        levels.append(np.maximum(left, right) if how == "max" else np.minimum(left, right))
        k += 1
    return tuple(levels)


def _rq(levels, lo: int, hi: int, how: str) -> float:
    length = hi - lo
    k = int(math.log2(length))
    span = 1 << k
    left = float(levels[k][lo])
    right = float(levels[k][hi - span])
    if how == "max":
        return left if left >= right else right
    return left if left <= right else right


class _Range:
    """Rightmost line in a slice whose value is not the quiet one."""

    def __init__(self, values: np.ndarray) -> None:
        n = len(values)
        size = 1
        while size < max(n, 1):
            size *= 2
        self.n = n
        self.size = size
        self.values = values
        self.low = np.full(2 * size, np.inf)
        self.high = np.full(2 * size, -np.inf)
        if n:
            self.low[size:size + n] = values
            self.high[size:size + n] = values
        span = size // 2
        while span >= 1:
            self.low[span:2 * span] = np.minimum(self.low[2 * span:4 * span:2], self.low[2 * span + 1:4 * span:2])
            self.high[span:2 * span] = np.maximum(self.high[2 * span:4 * span:2], self.high[2 * span + 1:4 * span:2])
            span //= 2

    def rightmost_ne(self, lo: int, hi: int, target: float) -> int:
        if lo >= hi or self.n == 0:
            return -1
        if self.values[hi - 1] != target:
            return hi - 1
        return self._walk(1, 0, self.size, lo, hi, target)

    def _walk(self, node: int, start: int, end: int, lo: int, hi: int, target: float) -> int:
        if start >= hi or end <= lo or start >= self.n:
            return -1
        inside = lo <= start and end <= hi
        if inside and self.low[node] == target and self.high[node] == target:
            return -1
        if end - start == 1:
            return start if self.low[node] != target else -1
        mid = (start + end) // 2
        found = self._walk(2 * node + 1, mid, end, lo, hi, target)
        if found >= 0:
            return found
        return self._walk(2 * node, start, mid, lo, hi, target)
