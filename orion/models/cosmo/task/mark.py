"""Die Marke. Eine Feuer nennt Entry und Stop. Der Exit ist der Entry der nächsten Feuer.

Die Uhr ist ``recv_ms``. Kein Raster. Eine Wende ist das Extrem plus Halt in die
Gegenrichtung. Sell-Maker am Hoch: Stop über dem Entry. Buy-Maker am Tief: Stop
unter dem Entry. Treffer: mindestens ``LEAD_MS`` vor dem Extrem, Entry knapp am
Extrem, Stop knapp jenseits, Entry als Maker erreicht, Stop nicht durchlaufen.
"""

from __future__ import annotations

from bisect import bisect_right

import numpy as np

from orion.models.cosmo.config import LEAD_MS, SLOTS
from orion.models.cosmo.read.grammar import Term, parse, render, tokens
from orion.models.cosmo.read.interpret import interpret


def median(values: list[float]) -> float:
    if not values:
        raise ValueError("a median needs a number")
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2

_PRICE = ("depth", "deal", "ticker", "fair", "index", "origin", "turn")
_PRICE_COLUMN = {
    ("ticker", "fair_price"),
    ("ticker", "index_price"),
    ("ticker", "bid1"),
    ("ticker", "ask1"),
}


def price(sentence: Term) -> bool:
    """A price. Size, funding and scale are not prices, and neither is an age or a count. After confirmation ``turn`` is the extreme price."""
    if sentence.grip in ("book", "entry"):
        return True
    if sentence.grip == "leaf":
        if len(sentence.args) == 1:
            return sentence.args[0] in _PRICE
        return (sentence.args[0], sentence.args[1]) in _PRICE_COLUMN
    child = sentence.args[0] if sentence.args and isinstance(sentence.args[0], Term) else None
    if sentence.grip in ("hold", "shift", "extreme", "first") and child is not None:
        return price(child)
    if sentence.grip == "gate" and len(sentence.args) == 2 and isinstance(sentence.args[1], Term):
        return price(sentence.args[1])
    if sentence.grip in ("plus", "distance"):
        kids = [arg for arg in sentence.args if isinstance(arg, Term)]
        return len(kids) == 2 and all(price(kid) or _scale(kid) for kid in kids)
    if sentence.grip == "offset":
        return price(sentence.args[0]) and _scale(sentence.args[1])
    return False


def _scale(sentence: Term) -> bool:
    """Scale is not a price. It may stand inside plus or distance, so a price can move by the turn scale."""
    return sentence.grip == "leaf" and sentence.args == ("scale",)


def sell(turn) -> bool:
    """A high ends an up-move. That fire is a sell. A low is a buy."""
    return turn.price > turn.origin


def sides(high: bool) -> tuple[str, str]:
    """Entry side, stop side. High: entry below, stop above. Low: the mirror."""
    if high:
        return "below", "above"
    return "above", "below"


def task() -> tuple[Term, ...]:
    """The one writing of this judge. Direction, entry band, stop beyond, both sides. The coming extreme price stays out."""
    return (
        parse("direction"),
        parse("band(entry,peak,width,below)"),
        parse("beyond(stop,peak,width,above)"),
        parse("band(entry,peak,width,above)"),
        parse("beyond(stop,peak,width,below)"),
    )


def quote(high: bool, extreme: float, scale: float) -> tuple[float, float] | None:
    """The judge rule. High: entry on the extreme, stop one scale above. Low: the mirror."""
    if scale <= 0:
        return None
    if high:
        entry, stop = float(extreme), float(extreme) + float(scale)
    else:
        entry, stop = float(extreme), float(extreme) - float(scale)
    if not ordered(entry, stop, high):
        return None
    return entry, stop


def task_tokens() -> tuple[str, ...]:
    """The task as the net reads it. ``hold`` carries the 200 ms lead."""
    names = ["hold"]
    for sentence in task():
        names.extend(tokens(sentence))
    return tuple(names)


def holds(entry: float, stop: float, extreme: float, high: bool, scale: float) -> bool:
    """The task sentences accept this pair. Band and beyond read the named prices."""
    if scale <= 0 or not ordered(entry, stop, high):
        return False
    entry_side, stop_side = sides(high)
    written = {render(sentence): sentence for sentence in task()}
    entry_ok = interpret(written[f"band(entry,peak,width,{entry_side})"], [], 1, named=entry, peak=extreme, width=scale)
    stop_ok = interpret(written[f"beyond(stop,peak,width,{stop_side})"], [], 1, held=stop, peak=extreme, width=scale)
    return entry_ok == 1.0 and stop_ok == 1.0


def ordered(entry: float | None, stop: float | None, high: bool) -> bool:
    """Sell: stop above entry. Buy: stop below entry."""
    if entry is None or stop is None or entry == stop:
        return False
    return stop > entry if high else stop < entry


def tick_at(tape, t: int) -> float | None:
    """The symbol tick. ``contract.price_unit`` lives on the tape."""
    return tape.tick_at(t)


def _near_values(values: np.ndarray, tick: float) -> float:
    if values.size < 2:
        return float(tick)
    diffs = np.abs(np.diff(values))
    if diffs.size:
        got = float(np.median(diffs))
        if got > 0:
            return got
    return float(tick)


def near_scale(path: list[tuple[int, float]], start_at: int, end_at: int, tick: float) -> float:
    """The local step of the visible path. MAD of the steps, floor the symbol tick."""
    if tick <= 0:
        return 0.0
    start = bisect_right(path, start_at - 1, key=lambda row: row[0]) if path else 0
    end = bisect_right(path, end_at, key=lambda row: row[0]) if path else 0
    if end - start < 2:
        return float(tick)
    values = np.fromiter((path[index][1] for index in range(start, end)), dtype=np.float64, count=end - start)
    return _near_values(values, tick)


def scale_on(path: list[tuple[int, float]], t: int, tick: float | None) -> float | None:
    """Living scale at ``t``. Missing tick or path: no scale."""
    if tick is None or tick <= 0:
        return None
    end = bisect_right(path, t, key=lambda row: row[0]) if path else 0
    if end == 0:
        return None
    got = near_scale(path, path[0][0], t, tick)
    return got if got > 0 else None


def scale_at(tape, t: int) -> float | None:
    """Living scale of this tape at ``t``. The confirmed ``scale`` leaf is not this unit."""
    tick = tick_at(tape, t)
    if tick is None or tick <= 0:
        return None
    _stamps, values, _heard = tape.path_view(t)
    if values.size == 0:
        return None
    got = _near_values(values, tick)
    return got if got > 0 else None


def hit(
    path: list[tuple[int, float]],
    named_at: int,
    entry: float,
    stop: float,
    extreme_at: int,
    confirmed_at: int,
    high: bool,
    lead_ms: int = LEAD_MS,
    origin_at: int | None = None,
    tick: float | None = None,
) -> bool:
    """Maker fill at a near entry. The near stop stays untouched through the confirmation."""
    if lead_ms < 0 or extreme_at - named_at < lead_ms or confirmed_at < extreme_at:
        return False
    extreme = _at(path, extreme_at)
    if extreme is None:
        return False
    scale = scale_on(path, named_at, tick)
    if scale is None or not holds(entry, stop, extreme, high, scale):
        return False
    entered = False
    for stamp, price in path:
        if stamp <= named_at or stamp > confirmed_at:
            continue
        if high:
            if price > stop:
                return False
            if price >= entry:
                entered = True
        else:
            if price < stop:
                return False
            if price <= entry:
                entered = True
    return entered


def nameable(origin_at: int, extreme_at: int, lead_ms: int = LEAD_MS) -> bool:
    """A stamp at least ``lead_ms`` before the extreme exists on the clock."""
    return origin_at <= extreme_at - lead_ms


def rest(
    path: list[tuple[int, float]],
    named_at: int,
    entry: float | None,
    stop: float | None,
    extreme_at: int,
    confirmed_at: int,
    high: bool,
    lead_ms: int = LEAD_MS,
    origin_at: int | None = None,
    tick: float | None = None,
) -> float:
    """0 on a hit. A failed name is 3. Rank is hit, near miss, far miss, failed. Distance stays inside the rank."""
    if entry is None or stop is None or not ordered(entry, stop, high):
        return 3.0
    band = _near(path, named_at, extreme_at, tick)
    if band is None:
        return 3.0
    extreme, scale = band
    gap = (_entry_gap(entry, extreme, high, scale) + _stop_gap(stop, extreme, high, scale)) / scale
    if hit(path, named_at, entry, stop, extreme_at, confirmed_at, high, lead_ms, origin_at, tick):
        return 0.0
    if holds(entry, stop, extreme, high, scale):
        return 0.5 + 0.4 * _band(gap)
    return 1.0 + 0.9 * _band(gap)


def _near(path, named_at, extreme_at, tick):
    extreme = _at(path, extreme_at)
    scale = scale_on(path, named_at, tick)
    if extreme is None or scale is None:
        return None
    return extreme, scale


def _entry_gap(entry: float, extreme: float, high: bool, scale: float) -> float:
    side, _stop_side = sides(high)
    if side == "below":
        return _gap(entry, extreme - scale, extreme)
    return _gap(entry, extreme, extreme + scale)


def _stop_gap(stop: float, extreme: float, high: bool, scale: float) -> float:
    _entry_side, side = sides(high)
    if side == "above":
        gap = _gap(stop, extreme, extreme + scale)
        if stop <= extreme:
            return max(gap, extreme - stop + scale)
        return gap
    gap = _gap(stop, extreme - scale, extreme)
    if stop >= extreme:
        return max(gap, stop - extreme + scale)
    return gap


def _gap(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo - value
    if value > hi:
        return value - hi
    return 0.0


def _band(gap: float) -> float:
    """Saturating distance in ``[0, 1)``. A far miss stays inside its rank."""
    if gap <= 0.0:
        return 0.0
    return gap / (1.0 + gap)


def _at(path: list[tuple[int, float]], stamp: int) -> float | None:
    found = None
    for at, price in path:
        if at == stamp:
            found = price
        elif at > stamp:
            break
    return found
