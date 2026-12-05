"""Eine Runde. Ein Satz wird gezählt. ``ask`` wird nicht gezählt. Der Kandidat ist der nächste Versuch."""

from __future__ import annotations

import time

import torch

from orion.models.cosmo.forecast import Forecast
from orion.models.cosmo.grammar import DEPTH, Term, depth, from_tokens, order, parse, render
from orion.models.cosmo.hours import Hours
from orion.models.cosmo.hound.pick import Choice, pick
from orion.models.cosmo.interpret import Message, interpret, series
from orion.models.cosmo.islands import Islands
from orion.models.cosmo.judge import Row, keeps, skill
from orion.models.cosmo.line import fit
from orion.models.cosmo.line import residual as line_residual
from orion.models.cosmo.looks import Looks
from orion.models.cosmo.trace.block import Block, SpanNote
from orion.models.cosmo.turn import find, past
from orion.models.cosmo.usual import median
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
) -> list[Block]:
    if sentence is None:
        choice = pick(score, dead=_dead(blocks), beam=beam)
        if choice.ask:
            return _ask(blocks, messages, hours, score, islands, book, usual, choice, post, url, model, soldier, tick, hold_ms, beam, repeats, line_steps, line_lr)
        sentence = choice.term
    if sentence is None:
        return blocks
    return _score(blocks, messages, hours, islands, book, usual, sentence, soldier, tick, hold_ms, repeats, line_steps, line_lr)


def exam(stand: str, book: Looks, soldier_skill: float | None, line_skill: float | None) -> str:
    """The last hours are opened once. They choose nothing about the searcher."""
    book.charge(stand, "last")
    result = "line" if soldier_skill is None or line_skill is None or soldier_skill <= line_skill else "soldier"
    book.note_open(stand, result)
    return result


def _ask(blocks, messages, hours, score, islands, book, usual, choice: Choice, post, url, model, soldier, tick, hold_ms, beam, repeats, line_steps, line_lr) -> list[Block]:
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
        return play(trail, messages, hours, score, islands, book, usual, post, url, model, soldier, tick, hold_ms, beam, sentence, repeats, line_steps, line_lr)
    try:
        return _body(trail, messages, hours, islands, book, usual, name, payload, choice.term, soldier, tick, hold_ms, repeats, line_steps, line_lr)
    except ValueError:
        return trail


def _body(blocks, messages, hours, islands, book, usual, name, source, discarded: Term | None, soldier, tick, hold_ms, repeats, line_steps, line_lr) -> list[Block]:
    if discarded is None:
        return blocks
    rows = _voices(messages, hours, discarded, soldier, tick, hold_ms, source)
    return _note(blocks, messages, hours, islands, book, usual, discarded, rows, source=source, name=name, repeats=repeats, tick=tick, hold_ms=hold_ms, line_steps=line_steps, line_lr=line_lr)


def _score(blocks, messages, hours, islands, book, usual, sentence: Term, soldier, tick, hold_ms, repeats, line_steps, line_lr) -> list[Block]:
    turns = find(messages, hold_ms=hold_ms, tick=tick) if messages else []
    closed = _closed(blocks)
    if _empty(sentence, messages, hours, turns, tick):
        block = Block(closed, "check", None, (), _tokens(sentence), (SpanNote(closed, None, None),), "dead", False, None, None, None, None)
        return [*blocks, block]
    rows = _voices(messages, hours, sentence, soldier, tick, hold_ms, None)
    return _note(blocks, messages, hours, islands, book, usual, sentence, rows, source=None, name=None, repeats=repeats, tick=tick, hold_ms=hold_ms, line_steps=line_steps, line_lr=line_lr)


def _voices(messages, hours: Hours, sentence: Term, soldier: Forecast | None, tick: float, hold_ms: int, source: str | None) -> list[Row]:
    if not messages:
        return []
    turns = find(messages, hold_ms=hold_ms, tick=tick)
    rows: list[Row] = []
    for turn in turns:
        if hours.role(turn.origin_at) != "middle" or hours.role(turn.confirmed) != "middle":
            continue
        if soldier is None:
            raise ValueError("the soldier is fitted on the learn hours")
        soldier.eval()
        visible = [message for message in messages if message.recv_ms <= turn.origin_at]
        visible.extend(past(turns, turn.origin_at, tick))
        started = time.perf_counter()
        points = series(sentence, visible, turn.origin_at)
        spent = time.perf_counter() - started
        if source is None:
            number = interpret(sentence, visible, turn.origin_at)
            guess = _soldier(soldier, points)
        else:
            number = run(source, points, max(spent * 10.0, 2.0))
            guess = None if number is None else _soldier(soldier, ((turn.origin_at, number),))
        if number is None or guess is None:
            continue
        rows.append(Row(turn.symbol, turn.at, turn.confirmed, (turn.price - turn.origin) / tick, guess))
    return rows


def _empty(sentence: Term, messages, hours: Hours, turns, tick: float) -> bool:
    seen: set[float] = set()
    for turn in turns:
        if not hours.learn(turn.origin_at):
            continue
        visible = [message for message in messages if message.recv_ms <= turn.origin_at]
        visible.extend(past(turns, turn.origin_at, tick))
        number = interpret(sentence, visible, turn.origin_at)
        if number is not None:
            seen.add(number)
    return len(seen) < 2


def _note(blocks, messages, hours, islands: Islands, book: Looks, usual, sentence: Term, rows: list[Row], source: str | None, name: str | None, repeats, tick: float, hold_ms: int, line_steps: int, line_lr: float) -> list[Block]:
    closed = _closed(blocks)
    rendered = f"{name}({render(sentence)})" if name else render(order(sentence))
    tokens = ((name,) + _tokens(sentence)) if name else _tokens(sentence)
    brake = _brake(messages, hours, sentence, tick, hold_ms, line_steps, line_lr)
    if not rows:
        return [*blocks, Block(closed, "check", None, (), tokens, (SpanNote(closed, None, brake),), "dead", False, None, None, None, None)]
    got = skill(rows, hours.middle[1] - 1, usual)
    if got is None:
        return [*blocks, Block(closed, "check", None, (), tokens, (SpanNote(closed, None, brake),), "dead", False, None, None, None, None)]
    charged = book.charge(rendered, "middle")
    taken = [*(repeats or []), got]
    kept = keeps(got, charged, taken)
    parent = _parent(islands)
    reading = islands.change(0, name or rendered, parent)
    islands.note(reading, got, kept)
    if kept and source is not None and name:
        body(name, source)
    return [*blocks, Block(closed, "check", reading.island, reading.parents, tokens, (SpanNote(closed, sum(taken) / len(taken), brake),), "kept" if kept else "dead", False, None, None, None, None)]


def _closed(blocks: list[Block]):
    if not blocks:
        return ()
    return blocks[-1].lage


def _brake(messages, hours: Hours, sentence: Term, tick: float, hold_ms: int, steps: int, lr: float) -> float | None:
    """The line's residual on the middle hour. Fit on the front hour only."""
    if not messages:
        return None
    turns = find(messages, hold_ms=hold_ms, tick=tick)
    front_x: list[float] = []
    front_y: list[float] = []
    mid_x: list[float] = []
    mid_y: list[float] = []
    for turn in turns:
        hour = hours.bucket(turn.origin_at)
        if hour is None or hours.bucket(turn.confirmed) != hour:
            continue
        role = hours.role(turn.origin_at)
        if role not in ("front", "middle"):
            continue
        visible = [message for message in messages if message.recv_ms <= turn.origin_at]
        visible.extend(past(turns, turn.origin_at, tick))
        number = interpret(sentence, visible, turn.origin_at)
        if number is None:
            continue
        y = (turn.price - turn.origin) / tick
        if role == "front":
            front_x.append(number)
            front_y.append(y)
        else:
            mid_x.append(number)
            mid_y.append(y)
    if len(front_x) < 2 or not mid_x:
        return None
    weight = fit(torch.tensor(front_x, dtype=torch.float32).reshape(-1, 1), torch.tensor(front_y, dtype=torch.float32), steps=steps, lr=lr)
    error = line_residual(weight, torch.tensor(mid_x, dtype=torch.float32).reshape(-1, 1), torch.tensor(mid_y, dtype=torch.float32))
    return median([float(item) for item in error])


def _soldier(soldier: Forecast, points) -> float | None:
    if not points:
        return None
    import torch

    values = torch.tensor([[value for _at, value in points]], dtype=torch.float32)
    with torch.no_grad():
        quantiles = soldier(values)
    return float(quantiles[0, -1, 1])


def _dead(blocks: list[Block]) -> set[str]:
    found = set()
    for block in blocks:
        if block.ask or block.verdict is None or not block.sentence:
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
