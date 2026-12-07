"""Die erste Spur. Blätter und Tiefe 1, vorn angepasst, hinten gezählt. Niemand sitzt auf einer Insel."""

from __future__ import annotations

from itertools import product

import torch

from orion.models.cosmo.grammar import Term, atoms, depth_one, render, tokens
from orion.models.cosmo.hours import Hours
from orion.models.cosmo.interpret import Message, at as reading
from orion.models.cosmo.line import fit, residual
from orion.models.cosmo.mark import hit, ordered, price
from orion.models.cosmo.tape import Tape
from orion.models.cosmo.trace.block import Block, SpanNote
from orion.models.cosmo.trace.lage import lage
from orion.models.cosmo.turn import find_points, past
from orion.models.cosmo.usual import median


def write(
    messages: list[Message],
    hours: Hours,
    hold_ms: int = 200,
    tick: float = 1.0,
    steps: int = 800,
    lr: float = 0.05,
    entry: Term | None = None,
    stop: Term | None = None,
    exit: Term | None = None,
) -> list[Block]:
    """One block per sentence. One span per back hour. An empty rest stays on the span.

    The line learns the miss of entry, stop and exit. It is fit on the front
    hours. A trail without that mark does not fit the tip.
    """
    return _trail(Tape.from_messages(messages), hours, hold_ms, tick, steps, lr, entry, stop, exit)


def ingest(
    messages,
    hours: Hours,
    hold_ms: int = 200,
    tick: float = 1.0,
    steps: int = 800,
    lr: float = 0.05,
    entry: Term | None = None,
    stop: Term | None = None,
    exit: Term | None = None,
) -> list[Block]:
    """The same trail as ``write``. The iterator is appended once and then dropped."""
    tape = Tape()
    for message in messages:
        tape.append(message)
    return _trail(tape, hours, hold_ms, tick, steps, lr, entry, stop, exit)


def _trail(tape: Tape, hours: Hours, hold_ms: int, tick: float, steps: int, lr: float, entry, stop, exit) -> list[Block]:
    turns = find_points(tape.price_path(), tape.symbol, hold_ms, tick) if tape.symbol is not None else []
    sentences = list(atoms()) + list(depth_one())
    names = [render(sentence) for sentence in sentences]
    queries = _queries(tape, turns, hours, tick, hold_ms, entry, stop, exit)
    columns = {name: [] for name in names}
    for moment, _hour, _y, _turn in queries:
        extra = tuple(past(turns, moment, tick))
        for name, sentence in zip(names, sentences):
            columns[name].append(reading(sentence, tape, moment, extra))
    front = lage(_slice(columns, queries, hours.front))
    atom_names = {render(sentence) for sentence in atoms()}
    blocks: list[Block] = []
    for sentence, name in zip(sentences, names):
        used = [other for other in names if other in atom_names and other != name] if name in atom_names else [name]
        weight = _line(queries, columns, used, hours.front, steps, lr)
        spans, closed = _spans(queries, columns, used, weight, hours, front)
        blocks.append(
            Block(
                lage=closed,
                origin="learn",
                island=None,
                parents=(),
                sentence=tokens(sentence),
                spans=spans,
                verdict=None,
                ask=False,
                killed=None,
                legal=None,
                killed_logit=None,
                gap=None,
            )
        )
    return blocks


def _queries(tape: Tape, turns, hours: Hours, tick: float, hold_ms: int, entry: Term | None, stop: Term | None, exit: Term | None):
    path = tape.price_path()
    found = []
    marked = entry is not None and stop is not None and exit is not None
    for turn in turns:
        hour = hours.bucket(turn.origin_at)
        if hour is None or hours.bucket(turn.confirmed) != hour:
            continue
        if hours.role(turn.origin_at) not in ("front", "back"):
            continue
        if not marked:
            found.append((turn.origin_at, hour, None, turn))
            continue
        placed = _placed(entry, stop, exit, tape, turns, path, turn, tick, hold_ms)
        if placed is None:
            continue
        moment, asked, protected, target = placed
        flag = hit(path, moment, asked, protected, target, turn.at, turn.confirmed, hold_ms)
        found.append((moment, hour, 0.0 if flag else 1.0, turn))
    return found


def _placed(entry, stop, exit, tape: Tape, turns, path, turn, tick, hold_ms):
    if not (price(entry) and price(stop) and price(exit)):
        return None
    latest = None
    for stamp, _price in path:
        if stamp < turn.origin_at or stamp > turn.at - hold_ms:
            continue
        extra = tuple(past(turns, stamp, tick))
        asked = reading(entry, tape, stamp, extra)
        protected = reading(stop, tape, stamp, extra)
        target = reading(exit, tape, stamp, extra)
        if not ordered(asked, protected, target):
            continue
        latest = (stamp, asked, protected, target)
    return latest


def probe(tape: Tape, hours: Hours, hold_ms: int = 200, tick: float = 1.0, menu: tuple[Term, ...] | None = None) -> list[tuple[str, str, str, int, int, int, int]]:
    """Score every price triple from ``menu`` with the hit rule.

    The default menu is the price atoms. A size, a rate, a turn or a scale is
    not a slot. Front counts as the search. Middle counts as the number that
    can be kept. The largest search rate is not a result.
    """
    source = tuple(atoms()) if menu is None else tuple(menu)
    menu = tuple(sentence for sentence in source if price(sentence))
    names = tuple(render(sentence) for sentence in menu)
    path = tape.price_path()
    turns = find_points(path, tape.symbol, hold_ms, tick) if tape.symbol is not None else []
    print(f"probe turns={len(turns)} menu={len(menu)}", flush=True)
    score = {(left, mid, right): [0, 0, 0, 0] for left, mid, right in product(names, names, names)}
    done = 0
    for turn in turns:
        if hours.bucket(turn.origin_at) != hours.bucket(turn.confirmed):
            continue
        role = hours.role(turn.origin_at)
        if role not in ("front", "middle"):
            continue
        slot = 0 if role == "front" else 2
        stamps = [stamp for stamp, _price in path if turn.origin_at <= stamp <= turn.at - hold_ms]
        if not stamps:
            continue
        grid = []
        for stamp in stamps:
            extra = tuple(past(turns, stamp, tick))
            grid.append(tuple(reading(sentence, tape, stamp, extra) for sentence in menu))
        latest: dict[tuple[int, int, int], tuple[int, float, float, float]] = {}
        for stamp, values in zip(stamps, grid):
            live = [index for index, value in enumerate(values) if value is not None]
            for i, j, k in product(live, repeat=3):
                asked, protected, target = values[i], values[j], values[k]
                if ordered(asked, protected, target):
                    latest[(i, j, k)] = (stamp, asked, protected, target)
        for (i, j, k), (stamp, asked, protected, target) in latest.items():
            row = score[(names[i], names[j], names[k])]
            row[slot] += 1
            if hit(path, stamp, asked, protected, target, turn.at, turn.confirmed, hold_ms):
                row[slot + 1] += 1
        done += 1
        if done % 10 == 0:
            print(
                f"probe {done}/{len(turns)} stamps={len(stamps)} search_fires={sum(item[0] for item in score.values())} search_hits={sum(item[1] for item in score.values())}",
                flush=True,
            )
    return [(left, mid, right, *counts) for (left, mid, right), counts in score.items()]


def _slice(columns, queries, hour: tuple[int, int]) -> dict[str, list[float | None]]:
    keep = [index for index, (_, got, _, _) in enumerate(queries) if got == hour]
    return {name: [values[index] for index in keep] for name, values in columns.items()}


def _line(queries, columns, names: list[str], hour: tuple[int, int], steps: int, lr: float):
    rows = []
    for index, (_at, got, y, _turn) in enumerate(queries):
        if got != hour:
            continue
        if y is None:
            continue
        vector = _vector(columns, names, index)
        if vector is None:
            continue
        rows.append((vector, y))
    if len(rows) < 2 or not names:
        return None
    features = torch.tensor([row[0] for row in rows], dtype=torch.float32)
    target = torch.tensor([row[1] for row in rows], dtype=torch.float32)
    return fit(features, target, steps=steps, lr=lr)


def _spans(queries, columns, names, weight, hours: Hours, front: tuple[tuple[str, float], ...]):
    closed = front
    notes: list[SpanNote] = []
    for hour in hours.backs():
        notes.append(SpanNote(closed, None, _rest(queries, columns, names, weight, hour)))
        picture = lage(_slice(columns, queries, hour))
        if picture:
            closed = picture
    if not notes:
        notes.append(SpanNote(closed, None, None))
    return tuple(notes), closed


def _rest(queries, columns, names: list[str], weight, hour: tuple[int, int]) -> float | None:
    if weight is None:
        return None
    rows_x = []
    rows_y = []
    for index, (_at, got, y, _turn) in enumerate(queries):
        if got != hour:
            continue
        if y is None:
            continue
        vector = _vector(columns, names, index)
        if vector is None:
            continue
        rows_x.append(vector)
        rows_y.append(y)
    if not rows_x:
        return None
    error = residual(weight, torch.tensor(rows_x, dtype=torch.float32), torch.tensor(rows_y, dtype=torch.float32))
    return median([float(item) for item in error])


def _vector(columns, names: list[str], index: int) -> list[float] | None:
    vector = []
    for name in names:
        value = columns[name][index]
        if value is None:
            return None
        vector.append(value)
    return vector
