"""The caller of ``run``. One net, one step memory, for the whole window.

A batch is appended and dropped. The net proposes three prices. The hit rule
scores that proposal. The step sees only that proposal. No answer is written in.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from queue import Queue
from threading import Thread

import torch

from orion.models.cosmo.grammar import Term, order, render, tokens, vocab
from orion.models.cosmo.hound.fit import step
from orion.models.cosmo.hound.net import Net
from orion.models.cosmo.hound.pick import pick
from orion.models.cosmo.interpret import Message, at
from orion.models.cosmo.mark import hit, ordered, price
from orion.models.cosmo.tape import Tape
from orion.models.cosmo.trace.block import Block, SpanNote
from orion.models.cosmo.turn import Walk, past
from orion.orchestration.run import run

_ATOMS = ("depth", "deal", "ticker", "fair", "index", "origin", "book")


@dataclass(frozen=True)
class Ride:
    rows: int
    turns: int
    steps: int
    hits: int
    quiet: int
    said: str


def along(window: tuple[int, int], symbol: int, hold_ms: int = 200, tick: float = 1.0, lr: float = 1e-3, log=None) -> Ride:
    """Read ``window`` through ``run`` and keep one net across the confirmed turns."""
    return _follow(run(window, symbol), symbol, hold_ms, tick, lr, log)


def _follow(batches, symbol: int, hold_ms: int, tick: float, lr: float, log) -> Ride:
    net = Net()
    net.fit_vocab()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    tape = Tape()
    names = _Sides()
    walk = Walk()
    path: list[tuple[int, float]] = []
    context: list[Block] = []
    last: float | None = None
    seen = 0
    rows = 0
    steps = 0
    hits = 0
    quiet = 0
    said = ""
    pending: list = []
    deal_at: int | None = None

    def _score(turn) -> None:
        nonlocal steps, hits, quiet, context, said
        steps, hits, quiet, context, spoken = _learn(net, opt, tape, path, turn, context, hold_ms, tick, steps, hits, quiet)
        if spoken:
            said = spoken
        if log is not None and spoken and steps % 10 == 0:
            log(rows, steps, hits, spoken)

    def _flush(force: bool) -> None:
        still = []
        for turn in pending:
            if force or (deal_at is not None and deal_at >= turn.at - hold_ms):
                _score(turn)
            else:
                still.append(turn)
        pending[:] = still

    for name, batch in _ahead(batches):
        incoming = names.take(_messages(name, batch, symbol))
        rows += batch.num_rows
        del batch
        for message in incoming:
            tape.append(message)
            if message.stream == "deal":
                deal_at = message.recv_ms
        while seen < len(tape._mid_at):
            stamp = tape._mid_at[seen]
            mid = tape._mid[seen]
            seen += 1
            if mid == last:
                continue
            path.append((stamp, mid))
            last = mid
        before = len(walk.turns)
        if tape.symbol is not None:
            walk.extend(path, symbol, hold_ms, tick)
        pending.extend(walk.turns[before:])
        _flush(False)
    if tape.symbol is not None:
        before = len(walk.turns)
        walk.extend(path, symbol, hold_ms, tick, closed=True)
        pending.extend(walk.turns[before:])
        _flush(True)
    return Ride(rows, len(walk.turns), steps, hits, quiet, said)


def _learn(net, opt, tape, path, turn, context, hold_ms, tick, steps, hits, quiet):
    open_names = _open(tape, turn, hold_ms)
    proposal = _propose(net, context, open_names)
    if proposal is None:
        return steps, hits, quiet + 1, context, ""
    flag = _judge(tape, path, turn, proposal, hold_ms)
    if flag is None:
        return steps, hits, quiet + 1, context, ""
    piece = _piece(proposal, flag)
    step(net, opt, piece)
    for message in past([turn], turn.confirmed, tick):
        tape.append(message)
    said = " ".join(render(order(term)) for term in proposal)
    return steps + 1, hits + int(flag), quiet, piece, said


def _open(tape, turn, hold_ms: int) -> tuple[str, ...]:
    """Price atoms that already have a number. The rule is not consulted."""
    stamp = turn.at - hold_ms
    if stamp < turn.origin_at:
        return ()
    found = []
    for name in _ATOMS:
        term = Term("book") if name == "book" else Term("leaf", (name,))
        if at(term, tape, stamp) is not None:
            found.append(name)
    return tuple(found)


def _propose(net, context: list[Block], open_names: tuple[str, ...]):
    """Three prices from the net. The hit rule has not seen them yet."""
    if len(open_names) < 3:
        return None
    names = vocab()
    allowed = set(open_names)
    dead: set[str] = set()
    chosen = []

    def score(prefix, net=net, context=context, dead=dead, names=names, allowed=allowed):
        with torch.no_grad():
            raw = [float(value) for value in net.logits(context, prefix).detach()]
        if prefix:
            return raw
        live = [value for name, value in zip(names, raw) if name in allowed and name not in dead]
        floor = (max(live) if live else 0.0) - 30.0
        masked = []
        for name, value in zip(names, raw):
            if name in allowed and name not in dead:
                masked.append(value)
            else:
                masked.append(floor)
        return masked

    for _ in range(3):
        choice = pick(score, dead=dead, beam=4)
        if choice.ask or choice.term is None or not price(choice.term):
            return None
        chosen.append(choice.term)
        dead.add(render(order(choice.term)))
    return tuple(chosen)


def _judge(tape, path, turn, proposal, hold_ms: int) -> bool | None:
    """The hit rule on this proposal. Silence is no score."""
    entry, stop, exit = proposal
    latest = None
    for stamp, _price in path:
        if stamp < turn.origin_at or stamp > turn.at - hold_ms:
            continue
        asked = _number(tape, entry, stamp)
        protected = _number(tape, stop, stamp)
        target = _number(tape, exit, stamp)
        if ordered(asked, protected, target):
            latest = (stamp, asked, protected, target)
    if latest is None:
        return None
    stamp, asked, protected, target = latest
    return hit(path, stamp, asked, protected, target, turn.at, turn.confirmed, hold_ms)


def _number(tape, term, stamp: int) -> float | None:
    """The atom's last number at or before ``stamp``. Same reading as ``at`` for these atoms."""
    if term.grip == "book":
        end = bisect_right(tape._mid_at, stamp)
        if end == 0:
            return None
        return tape._mid[end - 1]
    if term.grip == "leaf":
        stream = str(term.args[0])
        end = bisect_right(tape._recv[stream], stamp)
        if end == 0:
            return None
        return tape._value[stream][end - 1]
    return at(term, tape, stamp)


def _piece(proposal, flag: bool) -> list[Block]:
    score = 1.0 if flag else 0.0
    miss = 0.0 if flag else 1.0
    note = SpanNote((), score, miss)
    return [Block((), "learn", None, (), tokens(term), (note,), None, False, None, None, None, None) for term in proposal]


def _ahead(batches):
    """The next batch is fetched while the current one is in the step."""
    box: Queue = Queue(maxsize=1)

    def pump() -> None:
        try:
            for item in batches:
                box.put(item)
            box.put(None)
        except BaseException as exc:
            box.put(exc)

    Thread(target=pump, daemon=True).start()
    while True:
        item = box.get()
        if item is None:
            break
        if isinstance(item, BaseException):
            raise item
        yield item


def _messages(name: str, batch, symbol: int) -> list[Message]:
    count = batch.num_rows
    stamps = batch.column("recv_ms").to_pylist()
    prices = batch.column("price").to_pylist()
    sizes = batch.column("qty").to_pylist() if "qty" in batch.schema.names else [0.0] * count
    sides = batch.column("side").to_pylist() if name == "depth" and "side" in batch.schema.names else [""] * count
    leaf = {"depth": "depth", "deal": "deal", "ticker": "ticker", "fair_price": "fair", "index_price": "index", "funding": "funding"}[name]
    rows = []
    for stamp, price, size, side in zip(stamps, prices, sizes, sides):
        if price is None:
            raise ValueError("a stream has no number")
        rows.append(Message(symbol, leaf, int(stamp), float(price), "" if side is None else str(side), 0.0 if size is None else float(size)))
    return rows


class _Sides:
    """Name integer depth codes from the first uncrossed book. The waiting rows are only that prefix."""

    def __init__(self) -> None:
        self.names: dict[str, str] | None = None
        self.resting: dict[tuple[str, float], float] = {}
        self.waiting: list[Message] = []

    def take(self, messages: list[Message]) -> list[Message]:
        out: list[Message] = []
        for message in messages:
            if message.stream != "depth" or message.side in ("", "bid", "ask"):
                out.append(message)
                continue
            if self.names is None:
                self.waiting.append(message)
                self._note(message)
                found = self._uncrossed()
                if found is None:
                    continue
                self.names = found
                out.extend(self._apply(item) for item in self.waiting)
                self.waiting = []
            else:
                out.append(self._apply(message))
        return out

    def _note(self, message: Message) -> None:
        key = (message.side, message.value)
        if message.size == 0:
            self.resting.pop(key, None)
        else:
            self.resting[key] = message.size

    def _uncrossed(self) -> dict[str, str] | None:
        levels: dict[str, list[float]] = {}
        for (side, price), size in self.resting.items():
            if size > 0:
                levels.setdefault(side, []).append(price)
        if len(levels) < 2:
            return None
        left, right = list(levels)
        if max(levels[left]) < min(levels[right]):
            return {left: "bid", right: "ask"}
        if max(levels[right]) < min(levels[left]):
            return {right: "bid", left: "ask"}
        return None

    def _apply(self, message: Message) -> Message:
        return Message(message.symbol, message.stream, message.recv_ms, message.value, self.names[message.side], message.size)
