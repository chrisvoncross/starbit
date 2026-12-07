"""Die Ausführung. Sie nimmt einen Vorschlag und die Daten, die bis zu diesem Augenblick da sind, und macht daraus eine Zahl."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from orion.models.cosmo.grammar import STREAMS, Term, abbreviations, bodies, parse
from orion.models.cosmo.tape import Tape


@dataclass(frozen=True)
class Message:
    symbol: int
    stream: str
    recv_ms: int
    value: float
    side: str = ""
    size: float = 0.0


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


def at(sentence: Term, tape: Tape, t: int, extra: tuple[Message, ...] = ()) -> float | None:
    """The number the sentence names at t. A later row on the tape is not read."""
    return _eval(sentence, _View(tape, t, extra)).number


def interpret(sentence: Term, messages: list[Message], t: int) -> float | None:
    """The number the sentence names at t. Nothing after t is readable."""
    return _once(sentence, messages, t).number


def numbers(sentences: list[Term], messages: list[Message], t: int) -> list[float | None]:
    """Many sentences, one sort. The same number ``interpret`` would return."""
    ordered = _check(messages, t)
    view = _View(Tape.from_messages(ordered), t)
    return [_eval(sentence, view).number for sentence in sentences]


def series(sentence: Term, messages: list[Message], t: int) -> tuple[tuple[int, float], ...]:
    """The points of the sentence up to t."""
    return _once(sentence, messages, t).points


def _once(sentence: Term, messages: list[Message], t: int) -> _Got:
    return _eval(sentence, _View(Tape.from_messages(_check(messages, t)), t))


def _check(messages: list[Message], t: int) -> tuple[Message, ...]:
    if any(message.recv_ms > t for message in messages):
        raise ValueError("a message is after t")
    if messages and any(message.symbol != messages[0].symbol for message in messages):
        raise ValueError("one symbol")
    for message in messages:
        if message.stream not in STREAMS:
            raise ValueError("not a stream")
        if message.stream == "depth" and message.side not in ("bid", "ask"):
            raise ValueError("a depth message names a side")
        if message.stream == "depth" and message.size < 0:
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
        return _leaf(str(sentence.args[0]), view)
    if sentence.grip == "size":
        return _quantity(str(sentence.args[0].args[0]), view)
    if sentence.grip == "book":
        return _book(view)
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
    from orion.models.cosmo.voice.run import run

    return run(bodies()[grip], points, limit)


def _quantity(stream: str, view: _View) -> _Got:
    rows = list(view.tape.sizes(stream, view.t))
    rows.extend((message.recv_ms, message.size) for message in view.extra if message.stream == stream and message.recv_ms <= view.t)
    if not rows:
        return _Got(None, None, ())
    rows.sort()
    at, number = rows[-1]
    return _Got(number, at, tuple(rows))


def _leaf(stream: str, view: _View) -> _Got:
    rows = list(view.tape.points(stream, view.t))
    rows.extend((message.recv_ms, message.value) for message in view.extra if message.stream == stream and message.recv_ms <= view.t)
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
