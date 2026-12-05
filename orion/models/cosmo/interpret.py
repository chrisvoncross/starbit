"""Die Ausführung. Sie nimmt einen Vorschlag und die Daten, die bis zu diesem Augenblick da sind, und macht daraus eine Zahl."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from orion.models.cosmo.grammar import STREAMS, Term, abbreviations, bodies, parse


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


def interpret(sentence: Term, messages: list[Message], t: int) -> float | None:
    """The number the sentence names at t. Nothing after t is readable."""
    return _once(sentence, messages, t).number


def numbers(sentences: list[Term], messages: list[Message], t: int) -> list[float | None]:
    """Many sentences, one sort. The same number ``interpret`` would return."""
    ordered = _check(messages, t)
    return [_eval(sentence, ordered, t).number for sentence in sentences]


def series(sentence: Term, messages: list[Message], t: int) -> tuple[tuple[int, float], ...]:
    """The points of the sentence up to t."""
    return _once(sentence, messages, t).points


def _once(sentence: Term, messages: list[Message], t: int) -> _Got:
    return _eval(sentence, _check(messages, t), t)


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


def _eval(sentence: Term, messages: tuple[Message, ...], t: int) -> _Got:
    if sentence.grip in abbreviations():
        return _eval(parse(abbreviations()[sentence.grip]), messages, t)
    if sentence.grip in bodies():
        started = time.perf_counter()
        child = _eval(sentence.args[0], messages, t)
        spent = time.perf_counter() - started
        number = _body(sentence.grip, child.points, max(spent * 10.0, 2.0))
        if number is None:
            return _Got(None, None, ())
        return _Got(number, t, ((t, number),))
    if sentence.grip == "leaf":
        return _leaf(str(sentence.args[0]), messages)
    if sentence.grip == "size":
        return _quantity(str(sentence.args[0].args[0]), messages)
    if sentence.grip == "book":
        return _book(messages)
    if sentence.grip == "plus":
        left, right = _pair(sentence, messages, t)
        return _combine(left, right, lambda a, b: a + b)
    if sentence.grip == "product":
        left, right = _pair(sentence, messages, t)
        return _combine(left, right, lambda a, b: a * b)
    if sentence.grip == "distance":
        left, right = _pair(sentence, messages, t)
        return _combine(left, right, lambda a, b: abs(a - b))
    if sentence.grip == "not":
        return _not(_eval(sentence.args[0], messages, t))
    if sentence.grip == "log":
        return _log(_eval(sentence.args[0], messages, t))
    if sentence.grip == "sum":
        return _sum(sentence, messages, t)
    if sentence.grip == "first":
        return _first(sentence, messages, t)
    if sentence.grip == "extreme":
        return _extreme(sentence, messages, t)
    if sentence.grip == "relation":
        left, right = _pair(sentence, messages, t)
        if sentence.args[2] == "difference":
            return _combine(left, right, lambda a, b: a - b)
        return _combine(left, right, lambda a, b: None if b == 0 else a / b)
    if sentence.grip == "time":
        return _time(sentence, messages, t)
    if sentence.grip == "count":
        return _count(sentence, messages, t)
    if sentence.grip == "gate":
        cond, body = _pair(sentence, messages, t)
        return _gate(cond, body)
    raise ValueError("not a grip")


def _gate(cond: _Got, body: _Got) -> _Got:
    """At each point, a condition of zero contributes nothing."""
    flags = _points(cond)
    values = _points(body)
    if not flags or not values:
        return _Got(None, None, ())
    moments = sorted({at for at, _ in flags} | {at for at, _ in values})
    points: list[tuple[int, float]] = []
    for moment in moments:
        flag = _known(flags, moment)
        value = _known(values, moment)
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


def _quantity(stream: str, messages: tuple[Message, ...]) -> _Got:
    rows = tuple((message.recv_ms, message.size) for message in messages if message.stream == stream)
    if not rows:
        return _Got(None, None, ())
    at, number = rows[-1]
    return _Got(number, at, rows)


def _leaf(stream: str, messages: tuple[Message, ...]) -> _Got:
    rows = tuple((message.recv_ms, message.value) for message in messages if message.stream == stream)
    if not rows:
        return _Got(None, None, ())
    at, number = rows[-1]
    return _Got(number, at, rows)


def _book(messages: tuple[Message, ...]) -> _Got:
    resting: dict[tuple[str, float], float] = {}
    points: list[tuple[int, float]] = []
    for message in messages:
        if message.stream != "depth":
            continue
        key = (message.side, message.value)
        if message.size == 0:
            resting.pop(key, None)
        else:
            resting[key] = message.size
        mid = _mid(resting)
        if mid is not None:
            points.append((message.recv_ms, mid))
    if not points:
        return _Got(None, None, ())
    at, number = points[-1]
    return _Got(number, at, tuple(points))


def _mid(resting: dict[tuple[str, float], float]) -> float | None:
    bids = [price for (side, price), size in resting.items() if side == "bid" and size > 0]
    asks = [price for (side, price), size in resting.items() if side == "ask" and size > 0]
    if not bids or not asks:
        return None
    return (max(bids) + min(asks)) / 2


def _pair(sentence: Term, messages: tuple[Message, ...], t: int) -> tuple[_Got, _Got]:
    left, right = sentence.args[0], sentence.args[1]
    return _eval(left, messages, t), _eval(right, messages, t)


def _combine(left: _Got, right: _Got, op) -> _Got:
    left_points = _points(left)
    right_points = _points(right)
    if not left_points or not right_points:
        return _Got(None, None, ())
    moments = sorted({at for at, _ in left_points} | {at for at, _ in right_points})
    points: list[tuple[int, float]] = []
    for moment in moments:
        first = _known(left_points, moment)
        second = _known(right_points, moment)
        if first is None or second is None:
            continue
        number = op(first, second)
        if number is None:
            continue
        points.append((moment, number))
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


def _known(points: tuple[tuple[int, float], ...], moment: int) -> float | None:
    value = None
    for at, number in points:
        if at > moment:
            break
        value = number
    return value


def _time(sentence: Term, messages: tuple[Message, ...], t: int) -> _Got:
    left = _eval(sentence.args[0], messages, t)
    if len(sentence.args) == 1:
        if left.at is None:
            return _Got(None, None, ())
        return _Got(float(t - left.at), left.at, ())
    right = _eval(sentence.args[1], messages, t)
    if left.at is None or right.at is None:
        return _Got(None, None, ())
    if left.at == right.at:
        return _Got(0.0, left.at, ())
    if left.at < right.at:
        return _Got(-1.0, left.at, ())
    return _Got(1.0, right.at, ())


def _count(sentence: Term, messages: tuple[Message, ...], t: int) -> _Got:
    series = _eval(sentence.args[0], messages, t)
    since = _eval(sentence.args[2], messages, t)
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


def _first(sentence: Term, messages: tuple[Message, ...], t: int) -> _Got:
    series = _eval(sentence.args[0], messages, t)
    since = _eval(sentence.args[1], messages, t)
    if since.at is None:
        return _Got(None, None, ())
    for at, value in series.points:
        if since.at < at <= t:
            return _Got(float(value), at, ())
    return _Got(None, None, ())


def _sum(sentence: Term, messages: tuple[Message, ...], t: int) -> _Got:
    series = _eval(sentence.args[0], messages, t)
    since = _eval(sentence.args[1], messages, t)
    if since.at is None:
        return _Got(None, None, ())
    total = sum(value for at, value in series.points if since.at < at <= t)
    return _Got(float(total), t, ())


def _extreme(sentence: Term, messages: tuple[Message, ...], t: int) -> _Got:
    series = _eval(sentence.args[0], messages, t)
    since = _eval(sentence.args[2], messages, t)
    if since.at is None:
        return _Got(None, None, ())
    values = [value for at, value in series.points if since.at < at <= t]
    if not values:
        return _Got(None, None, ())
    level = max(values) if sentence.args[1] == "above" else min(values)
    return _Got(float(level), t, ())
