"""Eine Runde. Eine Marke wird gezählt. ``ask`` wird nicht gezählt. Der Kandidat ist der nächste Versuch."""

from __future__ import annotations

import time

from orion.models.cosmo.forecast import Forecast
from orion.models.cosmo.grammar import DEPTH, Term, depth, from_tokens, order, parse, render
from orion.models.cosmo.hours import Hours
from orion.models.cosmo.hound.pick import Choice, pick
from orion.models.cosmo.interpret import Message, interpret, series
from orion.models.cosmo.islands import Islands
from orion.models.cosmo.judge import Row, keeps, skill
from orion.models.cosmo.looks import Looks
from orion.models.cosmo.mark import follow, hit, lines, ordered
from orion.models.cosmo.trace.block import Block, SpanNote
from orion.models.cosmo.turn import find, past, prices
from orion.models.cosmo.voice.ask import propose
from orion.models.cosmo.voice.fold import body
from orion.models.cosmo.voice.read import text
from orion.models.cosmo.voice.run import run


def play(
    blocks: list[Block],
    messages: list[Message],
    hours: Hours,
    score,
    islands: Islands,
    book: Looks,
    usual: dict[int, float],
    post=None,
    url: str | None = None,
    model: str | None = None,
    soldier: Forecast | None = None,
    tick: float = 1.0,
    hold_ms: int = 200,
    beam: int = 4,
    sentence: Term | None = None,
    repeats: list[float] | None = None,
    line_steps: int = 800,
    line_lr: float = 0.05,
    entry: Term | None = None,
    stop: Term | None = None,
    exit: Term | None = None,
) -> list[Block]:
    del usual, soldier, line_steps, line_lr
    if entry is not None and stop is not None and exit is not None:
        return _score(blocks, messages, hours, islands, book, entry, stop, exit, None, None, tick, hold_ms, repeats)
    if sentence is not None and entry is not None and stop is not None:
        return _score(blocks, messages, hours, islands, book, entry, stop, sentence, None, None, tick, hold_ms, repeats)
    if sentence is not None:
        return _unmarked(blocks, sentence)
    choice = pick(score, dead=_dead(blocks), beam=beam)
    if choice.ask:
        return _ask(blocks, messages, hours, score, islands, book, choice, post, url, model, tick, hold_ms, beam, repeats, None, None)
    if choice.term is None:
        return blocks
    entry = choice.term
    second = pick(score, dead=_dead(blocks) | {render(order(entry))}, beam=beam)
    if second.ask:
        return _ask(blocks, messages, hours, score, islands, book, second, post, url, model, tick, hold_ms, beam, repeats, entry, None)
    if second.term is None:
        return blocks
    stop = second.term
    third = pick(score, dead=_dead(blocks) | {render(order(entry)), render(order(stop))}, beam=beam)
    if third.ask:
        return _ask(blocks, messages, hours, score, islands, book, third, post, url, model, tick, hold_ms, beam, repeats, entry, stop)
    if third.term is None:
        return blocks
    return _score(blocks, messages, hours, islands, book, entry, stop, third.term, None, None, tick, hold_ms, repeats)


def exam(stand: str, book: Looks, soldier_skill: float | None, line_skill: float | None) -> str:
    """The last hours are opened once. They choose nothing about the searcher."""
    book.charge(stand, "last")
    result = "line" if soldier_skill is None or line_skill is None or soldier_skill <= line_skill else "soldier"
    book.note_open(stand, result)
    return result


def _ask(blocks, messages, hours, score, islands, book, choice: Choice, post, url, model, tick, hold_ms, beam, repeats, entry: Term | None, stop: Term | None) -> list[Block]:
    closed = _closed(blocks)
    residual = _known_residual(blocks, choice.tokens)
    block = Block(closed, "check", None, (), choice.tokens, (SpanNote(closed, None, residual),), None, True, choice.killed, choice.legal, choice.killed_logit, choice.gap)
    trail = [*blocks, block]
    answer = propose(text(block, trail), post=post, url=url, model=model)
    if answer is None:
        return trail
    kind, name, payload = answer
    if kind == "sentence":
        try:
            sentence = order(parse(payload))
        except ValueError:
            return trail
        if depth(sentence) > DEPTH or render(sentence) in _dead(trail):
            return trail
        return play(trail, messages, hours, score, islands, book, {}, post, url, model, None, tick, hold_ms, beam, sentence, repeats, entry=entry, stop=stop)
    try:
        return _body(trail, messages, hours, islands, book, name, payload, choice.term, entry, stop, tick, hold_ms, repeats)
    except ValueError:
        return trail


def _body(blocks, messages, hours, islands, book, name, source, discarded: Term | None, entry: Term | None, stop: Term | None, tick, hold_ms, repeats) -> list[Block]:
    if discarded is None or entry is None or stop is None:
        return _unmarked(blocks, discarded)
    return _score(blocks, messages, hours, islands, book, entry, stop, discarded, source, name, tick, hold_ms, repeats)


def _unmarked(blocks, sentence: Term | None) -> list[Block]:
    closed = _closed(blocks)
    tokens = _tokens(sentence) if sentence is not None else ()
    block = Block(closed, "check", None, (), tokens, (SpanNote(closed, None, None),), "dead", False, None, None, None, None)
    return [*blocks, block]


def _score(blocks, messages, hours, islands, book, entry: Term, stop: Term, exit: Term, source: str | None, name: str | None, tick, hold_ms, repeats) -> list[Block]:
    turns = find(messages, hold_ms=hold_ms, tick=tick) if messages else []
    if _empty(entry, stop, exit, messages, hours, turns, tick, source):
        return _dead_block(blocks, entry, stop, exit, name)
    rows, marks = _voices(messages, hours, entry, stop, exit, turns, tick, hold_ms, source)
    return _note(blocks, islands, book, entry, stop, exit, rows, marks, source, name, repeats, hours)


def _voices(messages, hours: Hours, entry: Term, stop: Term, exit: Term, turns, tick: float, hold_ms: int, source: str | None):
    if not messages:
        return [], []
    path = prices(messages)
    rows: list[Row] = []
    marks: list[tuple[float, float, float]] = []
    for turn in turns:
        if hours.role(turn.origin_at) != "middle" or hours.role(turn.confirmed) != "middle":
            continue
        placed = _place(entry, stop, exit, messages, turns, path, turn, tick, hold_ms, source)
        if placed is None:
            continue
        at, asked, protected, target = placed
        flag = hit(path, at, asked, protected, target, turn.at, turn.confirmed, hold_ms)
        rows.append(Row(turn.symbol, turn.at, turn.confirmed, 1.0 if flag else 0.0))
        marks.append((asked, protected, target))
    return rows, marks


def _place(entry, stop, exit, messages, turns, path, turn, tick, hold_ms, source):
    latest = None
    for stamp, _price in path:
        if stamp < turn.origin_at or stamp > turn.at - hold_ms:
            continue
        visible = [message for message in messages if message.recv_ms <= stamp]
        visible.extend(past(turns, stamp, tick))
        named = _named(entry, stop, exit, visible, stamp, source)
        if named is None:
            continue
        latest = (stamp, named[0], named[1], named[2])
    return latest


def _named(entry: Term, stop: Term, exit: Term, messages, t: int, source: str | None):
    if source is None:
        return lines(entry, stop, exit, messages, t)
    asked = interpret(entry, messages, t)
    protected = interpret(stop, messages, t)
    started = time.perf_counter()
    points = series(exit, messages, t)
    spent = time.perf_counter() - started
    target = run(source, points, max(spent * 10.0, 2.0))
    if not ordered(asked, protected, target):
        return None
    return asked, protected, target


def _empty(entry, stop, exit, messages, hours: Hours, turns, tick: float, source: str | None) -> bool:
    seen = 0
    path = prices(messages) if messages else []
    for stamp, _price in path:
        if not hours.learn(stamp):
            continue
        visible = [message for message in messages if message.recv_ms <= stamp]
        visible.extend(past(turns, stamp, tick))
        if _named(entry, stop, exit, visible, stamp, source) is not None:
            seen += 1
    return seen < 2


def _note(blocks, islands: Islands, book: Looks, entry: Term, stop: Term, exit: Term, rows: list[Row], marks, source: str | None, name: str | None, repeats, hours: Hours) -> list[Block]:
    closed = _closed(blocks)
    rendered = _name(entry, stop, exit, name)
    tokens = _mark_tokens(entry, stop, exit, name)
    if not rows:
        return _dead_block(blocks, entry, stop, exit, name)
    got = skill(rows, hours.middle[1] - 1)
    if got is None:
        return _dead_block(blocks, entry, stop, exit, name)
    chain = follow(marks)
    charged = book.charge(rendered, "middle")
    taken = [*(repeats or []), got]
    kept = keeps(got, charged, taken)
    parent = _parent(islands)
    reading = islands.change(0, name or rendered, parent)
    islands.note(reading, got if chain is None else got + chain, kept)
    if kept and source is not None and name:
        body(name, source)
    return [*blocks, Block(closed, "check", reading.island, reading.parents, tokens, (SpanNote(closed, sum(taken) / len(taken), chain),), "kept" if kept else "dead", False, None, None, None, None)]


def _dead_block(blocks, entry: Term, stop: Term, exit: Term, name: str | None) -> list[Block]:
    closed = _closed(blocks)
    block = Block(closed, "check", None, (), _mark_tokens(entry, stop, exit, name), (SpanNote(closed, None, None),), "dead", False, None, None, None, None)
    return [*blocks, block]


def _name(entry: Term, stop: Term, exit: Term, name: str | None) -> str:
    left = render(order(entry))
    middle = render(order(stop))
    right = f"{name}({render(order(exit))})" if name else render(order(exit))
    return f"{left} | {middle} | {right}"


def _mark_tokens(entry: Term, stop: Term, exit: Term, name: str | None) -> tuple[str, ...]:
    side = ((name,) + _tokens(exit)) if name else _tokens(exit)
    return _tokens(entry) + ("mark",) + _tokens(stop) + ("mark",) + side


def _closed(blocks: list[Block]):
    if not blocks:
        return ()
    return blocks[-1].lage


def _dead(blocks: list[Block]) -> set[str]:
    found = set()
    for block in blocks:
        if block.ask or block.verdict is None or not block.sentence or "mark" in block.sentence:
            continue
        try:
            found.add(render(order(from_tokens(block.sentence))))
        except ValueError:
            continue
    return found


def _known_residual(blocks: list[Block], tokens: tuple[str, ...]) -> float | None:
    for block in reversed(blocks):
        if block.sentence == tokens and block.spans and block.spans[-1].residual is not None:
            return block.spans[-1].residual
    return None


def _parent(islands: Islands) -> str | None:
    living = islands.alive[0]
    if not living:
        return None
    return max(living, key=lambda item: item[1])[0].name


def _tokens(sentence: Term) -> tuple[str, ...]:
    from orion.models.cosmo.grammar import tokens

    return tokens(sentence)
