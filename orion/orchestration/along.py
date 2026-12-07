"""The caller of ``run``. One net, one step memory, for the whole window.

A batch is appended and dropped. A turn draws a chain of sentences and ends it
with three prices. The hit rule grades those three. The step moves by the
distance from that group. Each step writes the resume file.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from queue import Queue
from threading import Thread

import torch

from orion.models.cosmo.grammar import order, render, tokens, vocab
from orion.models.cosmo.hound.fit import Anchor, link, reference, steer
from orion.models.cosmo.hound.keep import KEEP, load, save
from orion.models.cosmo.hound.net import Net
from orion.models.cosmo.hound.pick import draw
from orion.models.cosmo.interpret import Message, at
from orion.models.cosmo.mark import hit, ordered, price
from orion.models.cosmo.tape import Tape
from orion.models.cosmo.trace.block import Block, SpanNote
from orion.models.cosmo.turn import Walk, past
from orion.orchestration.run import run

_GROUP = 16
_CHAIN = 4


@dataclass(frozen=True)
class Ride:
    rows: int
    turns: int
    steps: int
    hits: int
    quiet: int
    said: str


def along(window: tuple[int, int], symbol: int, hold_ms: int = 200, tick: float = 1.0, lr: float = 1e-3, log=None, keep=KEEP) -> Ride:
    """Read ``window`` through ``run`` and keep one net across the confirmed turns."""
    return _follow(run(window, symbol), symbol, hold_ms, tick, lr, log, keep)


def _follow(batches, symbol: int, hold_ms: int, tick: float, lr: float, log, keep=None) -> Ride:
    net = Net()
    net.fit_vocab()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    anchor = Anchor(reference(net))
    restored = load(keep, net, opt, anchor) if keep is not None else None
    tape = Tape()
    names = _Sides()
    walk = Walk()
    path: list[tuple[int, float]] = []
    context: list[Block] = []
    last: float | None = None
    seen = 0
    rows = 0
    steps = 0 if restored is None else restored["steps"]
    hits = 0 if restored is None else restored["hits"]
    quiet = 0 if restored is None else restored["quiet"]
    said = ""
    pending: list = []
    deal_at: int | None = None

    def _score(turn) -> None:
        nonlocal steps, hits, quiet, context, said
        before = steps
        steps, hits, quiet, context, spoken = _learn(net, opt, anchor, tape, path, turn, context, hold_ms, tick, steps, hits, quiet)
        if steps != before:
            said = spoken
            if keep is not None:
                save(keep, net, opt, anchor, steps, hits, quiet)
            if log is not None:
                log(rows, steps, hits, spoken)
        elif spoken and log is not None and (quiet == 1 or quiet % 10 == 0):
            said = spoken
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


def _learn(net, opt, anchor, tape, path, turn, context, hold_ms, tick, steps, hits, quiet):
    graded, example = _graded(net, context, tape, path, turn, hold_ms)
    if len(graded) < 2:
        return steps, hits, quiet + 1, context, example
    draws = [(sentences, reward) for sentences, reward, _said in graded]
    moved = steer(net, opt, anchor, context, draws)
    if not moved:
        return steps, hits, quiet + 1, context, ""
    for message in past([turn], turn.confirmed, tick):
        tape.append(message)
    best = max(graded, key=lambda item: item[1])
    return steps + 1, hits + sum(reward == 1.0 for _sentences, reward, _said in graded), quiet, _seen(graded), best[2]


def _graded(net, context, tape, path, turn, hold_ms: int):
    """Several draws. A draw that does not order stays out of the group."""
    names = vocab()
    graded = []
    example = ""
    for _ in range(_GROUP):
        spoken: list[Block] = []

        def score(prefix, spoken=spoken, context=context, net=net, names=names):
            with torch.no_grad():
                raw = net.logits(list(context) + spoken, prefix).detach()
            if raw.shape[0] != len(names):
                raise ValueError("one logit per token")
            return [float(value) for value in raw]

        thought = []
        for _step in range(_CHAIN):
            term = draw(score, price=False)
            if term is None:
                break
            thought.append(term)
            spoken.append(link(tokens(term)))
        prices = []
        for _slot in range(3):
            term = draw(score, price=True)
            if term is None or not price(term):
                prices = []
                break
            prices.append(term)
            spoken.append(link(tokens(term)))
        if len(prices) < 3:
            example = _chain(thought, prices, "short")
            continue
        flag = _judge(tape, path, turn, tuple(prices), hold_ms)
        if flag is None:
            example = _chain(thought, prices, "unordered")
            continue
        sentences = tuple((tokens(term), False) for term in thought) + tuple((tokens(term), True) for term in prices)
        said = _chain(thought, prices, "hit" if flag else "miss")
        graded.append((sentences, 1.0 if flag else 0.0, said))
    return graded, example


def _chain(thought, prices, mark: str) -> str:
    head = " ".join(render(order(term)) for term in thought)
    tail = " ".join(render(order(term)) for term in prices)
    body = f"{head} || {tail}".strip()
    return f"{body} {mark}".strip()


def _seen(graded) -> list[Block]:
    blocks = []
    for sentences, reward, _said in graded:
        note = SpanNote((), reward, 0.0 if reward else 1.0)
        for sentence in sentences:
            words = sentence[0] if len(sentence) == 2 and isinstance(sentence[1], bool) else sentence
            blocks.append(Block((), "learn", None, (), words, (note,), None, False, None, None, None, None))
    return blocks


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
