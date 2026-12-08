"""Die Marke. Drei Lesarten, drei Preise. Ein Griff bleibt eine Zahl."""

from __future__ import annotations

from orion.models.cosmo.grammar import Term
from orion.models.cosmo.interpret import Message, interpret


_PRICE = ("depth", "deal", "ticker", "fair", "index", "origin")
_PRICE_COLUMN = {
    ("ticker", "fair_price"),
    ("ticker", "index_price"),
    ("ticker", "max_bid_price"),
    ("ticker", "min_ask_price"),
    ("ticker", "low_24"),
    ("ticker", "high_24"),
    ("ticker", "bid1"),
    ("ticker", "ask1"),
}


def price(sentence: Term) -> bool:
    """A price. Size, funding, turn and scale are not prices, and neither is an age or a count."""
    if sentence.grip == "book":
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
    return False


def lines(entry: Term, stop: Term, exit: Term, messages: list[Message], t: int) -> tuple[float, float, float] | None:
    """The three prices named at t. Silence or an unordered triple is no mark."""
    if not (price(entry) and price(stop) and price(exit)):
        return None
    asked = interpret(entry, messages, t)
    protected = interpret(stop, messages, t)
    target = interpret(exit, messages, t)
    if not ordered(asked, protected, target):
        return None
    return asked, protected, target


def ordered(entry: float | None, stop: float | None, exit: float | None) -> bool:
    """The exit lies beyond the entry, and the stop lies behind it."""
    if entry is None or stop is None or exit is None:
        return False
    if len({entry, stop, exit}) < 3:
        return False
    return (exit > entry > stop) or (exit < entry < stop)


def hit(path: list[tuple[int, float]], named_at: int, entry: float, stop: float, exit: float, extreme_at: int, confirmed_at: int, lead_ms: int = 200) -> bool:
    """Price trades strictly through the entry and the exit, and not through the stop."""
    if lead_ms < 0 or extreme_at - named_at < lead_ms or confirmed_at < extreme_at:
        return False
    if not ordered(entry, stop, exit):
        return False
    above = entry > stop
    entered = False
    left = False
    for stamp, price in path:
        if stamp <= named_at or stamp > confirmed_at:
            continue
        if above:
            through_stop = price < stop
            through_entry = price > entry
            through_exit = price > exit
        else:
            through_stop = price > stop
            through_entry = price < entry
            through_exit = price < exit
        if through_stop:
            return False
        if through_entry:
            entered = True
        if through_exit:
            left = True
    return entered and left


def follow(marks: list[tuple[float, float, float]]) -> float | None:
    """Share of consecutive fires that form one chain.

    The exit named by the earlier fire is the entry named by the later one.
    The stop of the later fire is the earlier entry, the line just left.
    One fire has no link. A missing turn is allowed: only fires are chained.
    """
    if len(marks) < 2:
        return None
    links = 0
    for left, right in zip(marks, marks[1:]):
        if right[0] == left[2] and right[1] == left[0]:
            links += 1
    return links / (len(marks) - 1)
