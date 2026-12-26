"""Die Grammatik. Sie nennt die Griffe, aus denen eine Lesart gebaut werden darf. Sie schätzt keinen Preis."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from orion.models.cosmo.config import DEPTH

GRIPS = ("plus", "distance", "product", "book", "entry", "stop", "peak", "width", "direction", "relation", "time", "count", "sum", "extreme", "first", "log", "not", "gate", "size", "root", "factor", "shift", "recur", "hold", "latch", "step", "offset", "band", "beyond")
_NUMBER = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?")
STREAMS = (
    "depth",
    "deal",
    "ticker",
    "fair",
    "index",
    "funding",
    "kline",
    "depth_top",
    "depth_step",
    "contract",
    "turn",
    "origin",
    "scale",
)
_WORDS = ("difference", "ratio", "above", "below")
# One token per column. The bare stream stays the price, or the funding rate.
COLUMNS = {
    "depth_ts_ns": ("depth", "ts_ns"),
    "depth_cts_ns": ("depth", "cts_ns"),
    "depth_version": ("depth", "version"),
    "depth_order_count": ("depth", "order_count"),
    "depth_flag": ("depth", "flag"),
    "deal_ts_ns": ("deal", "ts_ns"),
    "deal_cts_ns": ("deal", "cts_ns"),
    "deal_trade_id": ("deal", "trade_id"),
    "deal_t": ("deal", "t"),
    "deal_o": ("deal", "o"),
    "deal_m": ("deal", "m"),
    "ticker_ts_ns": ("ticker", "ts_ns"),
    "ticker_fair_price": ("ticker", "fair_price"),
    "ticker_index_price": ("ticker", "index_price"),
    "ticker_max_bid_price": ("ticker", "max_bid_price"),
    "ticker_min_ask_price": ("ticker", "min_ask_price"),
    "ticker_low_24": ("ticker", "low_24"),
    "ticker_high_24": ("ticker", "high_24"),
    "ticker_bid1": ("ticker", "bid1"),
    "ticker_ask1": ("ticker", "ask1"),
    "ticker_volume24": ("ticker", "volume24"),
    "ticker_hold_vol": ("ticker", "hold_vol"),
    "ticker_amount24": ("ticker", "amount24"),
    "ticker_rise_fall_rate": ("ticker", "rise_fall_rate"),
    "ticker_rise_fall_value": ("ticker", "rise_fall_value"),
    "ticker_rise_fall_rates": ("ticker", "rise_fall_rates"),
    "ticker_rise_fall_rates_of_timezone": ("ticker", "rise_fall_rates_of_timezone"),
    "ticker_funding_rate": ("ticker", "funding_rate"),
    "fair_ts_ns": ("fair", "ts_ns"),
    "index_ts_ns": ("index", "ts_ns"),
    "funding_ts_ns": ("funding", "ts_ns"),
    "funding_max_rate": ("funding", "max_rate"),
    "funding_min_rate": ("funding", "min_rate"),
    "funding_next_settle_ms": ("funding", "next_settle_ms"),
    "funding_type": ("funding", "funding_type"),
    "depth_bid": ("depth", "bid"),
    "depth_ask": ("depth", "ask"),
    "depth_bid_size": ("depth", "bid_size"),
    "depth_ask_size": ("depth", "ask_size"),
    "deal_size": ("deal", "size"),
    "ticker_rise_fall_rate_1d": ("ticker", "rise_fall_rate_1d"),
    "ticker_rise_fall_rate_7d": ("ticker", "rise_fall_rate_7d"),
    "ticker_rise_fall_rate_30d": ("ticker", "rise_fall_rate_30d"),
    "ticker_rise_fall_rate_90d": ("ticker", "rise_fall_rate_90d"),
    "ticker_rise_fall_rate_180d": ("ticker", "rise_fall_rate_180d"),
    "ticker_rise_fall_rate_365d": ("ticker", "rise_fall_rate_365d"),
    "ticker_rise_fall_rate_24h": ("ticker", "rise_fall_rate_24h"),
    "ticker_rise_fall_rate_utc0": ("ticker", "rise_fall_rate_utc0"),
    "ticker_rise_fall_rate_utc8": ("ticker", "rise_fall_rate_utc8"),
    "kline_ts_ns": ("kline", "ts_ns"),
    "kline_interval": ("kline", "interval"),
    "kline_o": ("kline", "o"),
    "kline_c": ("kline", "c"),
    "kline_h": ("kline", "h"),
    "kline_l": ("kline", "l"),
    "kline_a": ("kline", "a"),
    "kline_q": ("kline", "q"),
    "kline_ro": ("kline", "ro"),
    "kline_rc": ("kline", "rc"),
    "kline_rh": ("kline", "rh"),
    "kline_rl": ("kline", "rl"),
    "depth_top_ts_ns": ("depth_top", "ts_ns"),
    "depth_top_cts_ns": ("depth_top", "cts_ns"),
    "depth_top_version": ("depth_top", "version"),
    "depth_top_bid": ("depth_top", "bid"),
    "depth_top_ask": ("depth_top", "ask"),
    "depth_top_bid_size": ("depth_top", "bid_size"),
    "depth_top_ask_size": ("depth_top", "ask_size"),
    "depth_top_flag": ("depth_top", "flag"),
    "depth_top_order_count": ("depth_top", "order_count"),
    "depth_step_ts_ns": ("depth_step", "ts_ns"),
    "depth_step_cts_ns": ("depth_step", "cts_ns"),
    "depth_step_version": ("depth_step", "version"),
    "depth_step_bid": ("depth_step", "bid"),
    "depth_step_ask": ("depth_step", "ask"),
    "depth_step_bid_size": ("depth_step", "bid_size"),
    "depth_step_ask_size": ("depth_step", "ask_size"),
    "depth_step_order_count": ("depth_step", "order_count"),
    "depth_step_step": ("depth_step", "step"),
    "depth_step_bid_market": ("depth_step", "bid_market_price"),
    "depth_step_ask_market": ("depth_step", "ask_market_price"),
    "contract_size": ("contract", "contract_size"),
    "contract_price_scale": ("contract", "price_scale"),
    "contract_vol_scale": ("contract", "vol_scale"),
    "contract_price_unit": ("contract", "price_unit"),
    "contract_vol_unit": ("contract", "vol_unit"),
    "contract_taker_fee": ("contract", "taker_fee"),
    "contract_maker_fee": ("contract", "maker_fee"),
    "contract_state": ("contract", "state"),
    "contract_opening_ms": ("contract", "opening_ms"),
}
COLUMN_OF = {pair: name for name, pair in COLUMNS.items()}
_OPEN: dict[str, tuple[str, str]] = {}


def column_token(stream: str, field: str) -> str:
    """One token for a column that arrived. Existing names stay where they are."""
    pair = (stream, field)
    found = COLUMN_OF.get(pair)
    if found is not None:
        return found
    name = f"{stream}_{field}"
    while name in COLUMNS or name in _OPEN or name in STREAMS:
        name = f"{name}_column"
    _OPEN[name] = pair
    COLUMN_OF[pair] = name
    return name


@dataclass(frozen=True)
class Term:
    grip: str
    args: tuple[Term | str, ...] = ()

    def __post_init__(self) -> None:
        if self.grip == "leaf":
            if len(self.args) == 1 and self.args[0] in STREAMS:
                return
            if len(self.args) == 2 and (self.args[0], self.args[1]) in COLUMN_OF:
                return
            raise ValueError("not a stream")
        if self.grip in abbreviations():
            if self.args:
                raise ValueError("an abbreviation takes nothing")
            return
        if self.grip in bodies():
            if not _terms(self.args, 1):
                raise ValueError("a body takes one sentence")
            return
        if self.grip not in GRIPS:
            raise ValueError("not a grip")
        if self.grip in ("book", "entry", "stop", "peak", "width", "direction"):
            if self.args:
                raise ValueError("book takes nothing")
            return
        if self.grip == "offset":
            if len(self.args) != 3 or not _terms(self.args[:2], 2) or self.args[2] not in ("above", "below"):
                raise ValueError("offset takes a price, a scale, and a side")
            return
        if self.grip in ("band", "beyond"):
            if len(self.args) != 4 or not _terms(self.args[:3], 3) or self.args[3] not in ("above", "below"):
                raise ValueError("a band takes a price, a center, a scale, and a side")
            return
        if self.grip in ("plus", "distance", "product", "gate"):
            if not _terms(self.args, 2):
                raise ValueError("two sentences")
            return
        if self.grip in ("not", "log", "root"):
            if not _terms(self.args, 1):
                raise ValueError("one sentence")
            return
        if self.grip == "hold":
            if len(self.args) != 2 or not isinstance(self.args[0], Term) or self.args[1] not in ("above", "below"):
                raise ValueError("a side")
            return
        if self.grip == "latch":
            if not _terms(self.args, 2):
                raise ValueError("two sentences")
            return
        if self.grip == "step":
            if len(self.args) != 5 or not isinstance(self.args[0], Term) or not isinstance(self.args[1], Term):
                raise ValueError("two sentences and three numbers")
            numbers = (_canon(self.args[2]), _canon(self.args[3]), _canon(self.args[4]))
            object.__setattr__(self, "args", (self.args[0], self.args[1], *numbers))
            return
        if self.grip in ("factor", "shift", "recur"):
            if len(self.args) != 2 or not isinstance(self.args[0], Term):
                raise ValueError("a sentence and a number")
            number = _canon(self.args[1])
            if self.grip == "shift" and (not number.isdigit() or number == "0"):
                raise ValueError("a shift steps back one or more points")
            object.__setattr__(self, "args", (self.args[0], number))
            return
        if self.grip == "size":
            if not _terms(self.args, 1) or self.args[0].grip != "leaf":
                raise ValueError("size is the quantity of one stream")
            return
        if self.grip == "time":
            if len(self.args) not in (1, 2) or not _terms(self.args, len(self.args)):
                raise ValueError("time takes one age or two orders")
            return
        if self.grip == "relation":
            if len(self.args) != 3 or not _terms(self.args[:2], 2) or self.args[2] not in ("difference", "ratio"):
                raise ValueError("a relation is a difference or a ratio")
            return
        if self.grip in ("sum", "first"):
            if len(self.args) != 2 or not _terms(self.args, 2) or self.args[1].grip != "time":
                raise ValueError("a clock")
            return
        if self.grip in ("count", "extreme"):
            if not _terms((self.args[0],), 1) or len(self.args) != 3 or self.args[1] not in ("above", "below"):
                raise ValueError("a side and a clock")
            since = self.args[2]
            if not isinstance(since, Term) or since.grip != "time":
                raise ValueError("a side and a clock")
            return
        raise ValueError("not a grip")


def render(node: Term) -> str:
    if node.grip == "leaf":
        if len(node.args) == 2:
            return COLUMN_OF[(node.args[0], node.args[1])]
        return str(node.args[0])
    if not node.args:
        return node.grip
    parts = [render(arg) if isinstance(arg, Term) else str(arg) for arg in node.args]
    return node.grip + "(" + ",".join(parts) + ")"


def parse(text: str) -> Term:
    node, pos = _parse(text, 0)
    if pos != len(text):
        raise ValueError("a reading name is a sentence")
    return node


def _terms(args: tuple[Term | str, ...], count: int) -> bool:
    return len(args) == count and all(isinstance(arg, Term) for arg in args)


def _parse(text: str, pos: int) -> tuple[Term, int]:
    name, pos = _word(text, pos)
    if pos < len(text) and text[pos] == "(":
        pos += 1
        args: list[Term | str] = []
        if pos >= len(text) or text[pos] != ")":
            while True:
                arg, pos = _parse_arg(text, pos)
                args.append(arg)
                if pos < len(text) and text[pos] == ",":
                    pos += 1
                    continue
                break
        if pos >= len(text) or text[pos] != ")":
            raise ValueError("a reading name is a sentence")
        return Term(name, tuple(args)), pos + 1
    if name in COLUMNS or name in _OPEN:
        return Term("leaf", (COLUMNS if name in COLUMNS else _OPEN)[name]), pos
    if name in ("book", "entry", "stop", "peak", "width", "direction"):
        return Term(name), pos
    if name in STREAMS:
        return Term("leaf", (name,)), pos
    if name in abbreviations():
        return Term(name), pos
    raise ValueError("a reading name is a sentence")


def _parse_arg(text: str, pos: int) -> tuple[Term | str, int]:
    literal, end = _literal(text, pos)
    if literal is not None:
        return literal, end
    name, end = _word(text, pos)
    if name in _WORDS and (end >= len(text) or text[end] != "("):
        return name, end
    return _parse(text, pos)


def _literal(text: str, pos: int) -> tuple[str | None, int]:
    found = _NUMBER.match(text, pos)
    if found is None:
        return None, pos
    return _canon(found.group()), found.end()


def _canon(text: str) -> str:
    if not isinstance(text, str) or _NUMBER.fullmatch(text) is None:
        raise ValueError("a number stands in the sentence")
    value = float(text)
    if value != value or abs(value) == float("inf"):
        raise ValueError("a number stands in the sentence")
    return format(value, ".12g")


def _word(text: str, pos: int) -> tuple[str, int]:
    if pos >= len(text) or not text[pos].isalpha():
        raise ValueError("a reading name is a sentence")
    start = pos
    pos += 1
    while pos < len(text) and (text[pos].isalnum() or text[pos] == "_"):
        pos += 1
    return text[start:pos], pos


ASK = "ask"
TIME1 = "time1"
TIME2 = "time2"
_ABBREV: dict[str, str] = {}
_BODIES: dict[str, str] = {}


def abbreviations() -> dict[str, str]:
    return _ABBREV


def bodies() -> dict[str, str]:
    return _BODIES


def admit(name: str, sentence: Term) -> None:
    """Register an abbreviation. The name is the sentence that already ran."""
    _claim(name)
    if _mentions(sentence, name):
        raise ValueError("an abbreviation does not contain its own name")
    _ABBREV[name] = render(sentence)


def admit_body(name: str, source: str) -> None:
    """Register a kept body. The source is the function, not a grip by agreement."""
    _claim(name)
    if "def body" not in source:
        raise ValueError("a body is a function")
    _BODIES[name] = source


def forget() -> None:
    """Drop registrations. Tests use this. A run does not."""
    _ABBREV.clear()
    _BODIES.clear()


def depth(node: Term) -> int:
    """A leaf and the book are depth 0. A grip is one plus its deepest sentence.

    The clock ``time(leaf)`` inside sum, count, extreme and first does not count.
    ``size`` of a leaf is the quantity of that row and stays depth 0.
    """
    if node.grip in _ABBREV:
        return depth(parse(_ABBREV[node.grip]))
    if node.grip in _BODIES:
        return 1 + depth(node.args[0])
    if node.grip in ("leaf", "book", "entry", "stop", "peak", "width", "direction"):
        return 0
    if node.grip == "size" and node.args[0].grip == "leaf":
        return 0
    if node.grip in ("sum", "count", "extreme", "first"):
        clock = node.args[-1]
        free = isinstance(clock, Term) and clock.grip == "time" and len(clock.args) == 1 and depth(clock.args[0]) == 0
        body = depth(node.args[0])
        if free:
            return 1 + body
        return 1 + max(body, depth(clock))
    kids = [arg for arg in node.args if isinstance(arg, Term)]
    if not kids:
        return 0
    return 1 + max(depth(kid) for kid in kids)


def order(node: Term) -> Term:
    """One order for plus, product and distance. The two writings are one reading."""
    args = tuple(order(arg) if isinstance(arg, Term) else arg for arg in node.args)
    if node.grip in ("plus", "product", "distance"):
        args = tuple(sorted(args, key=lambda arg: render(arg) if isinstance(arg, Term) else str(arg)))
    return Term(node.grip, args)


def vocab() -> tuple[str, ...]:
    """Leaves, grips, the two arities of time, and the four words. ``ask`` is not here.

    Clock channels are last, so earlier grip indices stay put.
    """
    grips = tuple(grip for grip in GRIPS if grip != "time")
    return STREAMS + tuple(COLUMNS) + grips + (TIME1, TIME2) + _WORDS + ("sit",) + tuple(_ABBREV) + tuple(_BODIES) + tuple(_OPEN)


def token_id(name: str) -> int:
    """Pad is 0. The one id of a vocab name. Task, Lesart und Grammatik lesen dieselbe Zahl."""
    return vocab().index(name) + 1


@lru_cache(maxsize=1)
def _channel_set() -> frozenset[str]:
    return frozenset()


def tokens(node: Term) -> tuple[str, ...]:
    """The sentence in prefix order."""
    if node.grip in _ABBREV:
        return (node.grip,)
    if node.grip == "leaf":
        if len(node.args) == 2:
            return (COLUMN_OF[(node.args[0], node.args[1])],)
        return (str(node.args[0]),)
    if node.grip in ("book", "entry", "stop", "peak", "width", "direction"):
        return (node.grip,)
    if node.grip == "offset":
        return ("offset",) + tokens(node.args[0]) + tokens(node.args[1]) + (str(node.args[2]),)
    if node.grip in ("band", "beyond"):
        return (node.grip,) + tokens(node.args[0]) + tokens(node.args[1]) + tokens(node.args[2]) + (str(node.args[3]),)
    if node.grip == "time":
        head = TIME1 if len(node.args) == 1 else TIME2
        out = [head]
        for arg in node.args:
            out.extend(tokens(arg))
        return tuple(out)
    if node.grip in ("relation",):
        return ("relation",) + tokens(node.args[0]) + tokens(node.args[1]) + (str(node.args[2]),)
    if node.grip in ("sum", "first"):
        return (node.grip,) + tokens(node.args[0]) + tokens(node.args[1])
    if node.grip in ("count", "extreme"):
        return (node.grip,) + tokens(node.args[0]) + (str(node.args[1]),) + tokens(node.args[2])
    if node.grip in _BODIES:
        return (node.grip,) + tokens(node.args[0])
    out = [node.grip]
    for arg in node.args:
        if isinstance(arg, Term):
            out.extend(tokens(arg))
        else:
            out.append(str(arg))
    return tuple(out)


def allows(place: str, token: str) -> bool:
    """A token may stand here only when the sentence can still end within depth 4."""
    if place == "relation":
        return token in ("difference", "ratio")
    if place == "side":
        return token in ("above", "below")
    if place == "clock":
        return token == TIME1
    if place == "number":
        return False
    if not place.startswith("expr"):
        return False
    if token in ("factor", "shift", "recur", "step"):
        return False
    budget = int(place.removeprefix("expr"))
    if token == "sit":
        return place == "expr4"
    if token in STREAMS or token in COLUMNS or token in _OPEN or token in ("book", "entry", "stop", "peak", "width", "direction") or token == "size":
        return True
    if token in _WORDS or token in _channel_set():
        return False
    if token in _ABBREV:
        return depth(parse(_ABBREV[token])) <= budget
    if token in GRIPS or token in (TIME1, TIME2) or token in _BODIES:
        return budget >= 1
    return False


def opened(place: str, token: str) -> tuple[str, ...]:
    """The slots a legal token opens, first slot first."""
    if place == "clock":
        return ("expr0",)
    if place in ("relation", "side", "number"):
        return ()
    budget = int(place.removeprefix("expr"))
    child = f"expr{budget - 1}"
    if token == "sit" or token in STREAMS or token in COLUMNS or token in _OPEN or token in ("book", "entry", "stop", "peak", "width", "direction") or token in _ABBREV:
        return ()
    if token == "offset":
        return (child, child, "side")
    if token in ("band", "beyond"):
        return (child, child, child, "side")
    if token == "size":
        return ("expr0",)
    if token in ("not", "log", "root", TIME1) or token in _BODIES:
        return (child,)
    if token in ("factor", "shift", "recur"):
        return (child, "number")
    if token == "hold":
        return (child, "side")
    if token == "latch":
        return (child, child)
    if token == "step":
        return (child, child, "number", "number", "number")
    if token in ("plus", "distance", "product", "gate", TIME2):
        return (child, child)
    if token == "relation":
        return (child, child, "relation")
    if token in ("sum", "first"):
        return (child, "clock")
    if token in ("count", "extreme"):
        return (child, "side", "clock")
    raise ValueError("not a grip")


def mask_bits() -> list[list[list[bool]]]:
    """Place kind by remaining depth by token. Entries live here and nowhere else."""
    names = vocab()
    kinds = ("expr", "relation", "side", "clock")
    table: list[list[list[bool]]] = []
    for kind in kinds:
        rows = []
        for rest in range(DEPTH + 1):
            place = f"expr{rest}" if kind == "expr" else kind
            if kind != "expr" and rest != 0:
                rows.append([False] * len(names))
                continue
            rows.append([allows(place, token) for token in names])
        table.append(rows)
    return table


def atoms() -> tuple[Term, ...]:
    leaves = tuple(Term("leaf", (name,)) for name in STREAMS)
    return leaves + (Term("book"), Term("entry"), Term("stop"), Term("peak"), Term("width"), Term("direction")) + tuple(Term("size", (leaf,)) for leaf in leaves)


def depth_one() -> tuple[Term, ...]:
    """Every legal reading of depth 1, commutative doubles written once."""
    base = atoms()
    found: dict[str, Term] = {}

    def add(node: Term) -> None:
        if depth(node) == 1:
            found[render(node)] = node

    for left in base:
        add(Term("not", (left,)))
        add(Term("log", (left,)))
        add(Term("root", (left,)))
        add(Term("hold", (left, "above")))
        add(Term("hold", (left, "below")))
        add(Term("time", (left,)))
        for right in base:
            add(Term("time", (left, right)))
            add(Term("gate", (left, right)))
            add(Term("latch", (left, right)))
            add(Term("sum", (left, Term("time", (right,)))))
            add(Term("first", (left, Term("time", (right,)))))
            for word in ("difference", "ratio"):
                add(Term("relation", (left, right, word)))
            for side in ("above", "below"):
                add(Term("count", (left, side, Term("time", (right,)))))
                add(Term("extreme", (left, side, Term("time", (right,)))))
    for grip in ("plus", "product", "distance"):
        for left in base:
            for right in base:
                add(order(Term(grip, (left, right))))
    return tuple(found.values())


def _mentions(node: Term, name: str) -> bool:
    if node.grip == name:
        return True
    return any(_mentions(arg, name) for arg in node.args if isinstance(arg, Term))


def _claim(name: str) -> None:
    if not name.isalpha() or name in GRIPS or name in STREAMS or name in _WORDS or name in (ASK, "leaf", "sit", TIME1, TIME2):
        raise ValueError("a grip already has a body")
    if name in _ABBREV or name in _BODIES:
        raise ValueError("a grip already has a body")


def from_tokens(sequence: tuple[str, ...]) -> Term:
    """A prefix sequence back to a sentence."""
    node, pos = _from(sequence, 0)
    if pos != len(sequence):
        raise ValueError("a reading name is a sentence")
    return node


def _from(sequence: tuple[str, ...], pos: int) -> tuple[Term, int]:
    token = sequence[pos]
    pos += 1
    if token in COLUMNS or token in _OPEN:
        return Term("leaf", (COLUMNS if token in COLUMNS else _OPEN)[token]), pos
    if token in STREAMS:
        return Term("leaf", (token,)), pos
    if token in ("book", "entry", "stop", "peak", "width", "direction"):
        return Term(token), pos
    if token == "offset":
        left, pos = _from(sequence, pos)
        right, pos = _from(sequence, pos)
        return Term("offset", (left, right, sequence[pos])), pos + 1
    if token in ("band", "beyond"):
        price, pos = _from(sequence, pos)
        center, pos = _from(sequence, pos)
        scale, pos = _from(sequence, pos)
        return Term(token, (price, center, scale, sequence[pos])), pos + 1
    if token == TIME1:
        child, pos = _from(sequence, pos)
        return Term("time", (child,)), pos
    if token == TIME2:
        left, pos = _from(sequence, pos)
        right, pos = _from(sequence, pos)
        return Term("time", (left, right)), pos
    if token in ("plus", "distance", "product", "gate"):
        left, pos = _from(sequence, pos)
        right, pos = _from(sequence, pos)
        return Term(token, (left, right)), pos
    if token in ("not", "log", "root"):
        child, pos = _from(sequence, pos)
        return Term(token, (child,)), pos
    if token == "hold":
        child, pos = _from(sequence, pos)
        return Term("hold", (child, sequence[pos])), pos + 1
    if token == "latch":
        left, pos = _from(sequence, pos)
        right, pos = _from(sequence, pos)
        return Term("latch", (left, right)), pos
    if token == "step":
        up, pos = _from(sequence, pos)
        reset, pos = _from(sequence, pos)
        return Term("step", (up, reset, sequence[pos], sequence[pos + 1], sequence[pos + 2])), pos + 3
    if token in ("factor", "shift", "recur"):
        child, pos = _from(sequence, pos)
        return Term(token, (child, sequence[pos])), pos + 1
    if token == "size":
        child, pos = _from(sequence, pos)
        return Term("size", (child,)), pos
    if token == "relation":
        left, pos = _from(sequence, pos)
        right, pos = _from(sequence, pos)
        return Term("relation", (left, right, sequence[pos])), pos + 1
    if token in ("sum", "first"):
        body, pos = _from(sequence, pos)
        clock, pos = _from(sequence, pos)
        return Term(token, (body, clock)), pos
    if token in ("count", "extreme"):
        body, pos = _from(sequence, pos)
        side = sequence[pos]
        clock, pos = _from(sequence, pos + 1)
        return Term(token, (body, side, clock)), pos
    if token in _ABBREV:
        return Term(token), pos
    if token in _BODIES:
        child, pos = _from(sequence, pos)
        return Term(token, (child,)), pos
    raise ValueError("not a grip")
