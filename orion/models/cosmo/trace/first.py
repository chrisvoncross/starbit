"""Die erste Spur. Blätter und Tiefe 1, vorn angepasst, hinten gezählt. Niemand sitzt auf einer Insel."""

from __future__ import annotations

import torch

from orion.models.cosmo.grammar import atoms, depth_one, render, tokens
from orion.models.cosmo.hours import Hours
from orion.models.cosmo.interpret import Message
from orion.models.cosmo.line import fit, residual
from orion.models.cosmo.sweep import sweep
from orion.models.cosmo.trace.block import Block, SpanNote
from orion.models.cosmo.trace.lage import lage
from orion.models.cosmo.turn import find, past
from orion.models.cosmo.usual import median


def write(messages: list[Message], hours: Hours, q: float = 2.0, hold_ms: int = 200, tick: float = 1.0, steps: int = 800, lr: float = 0.05) -> list[Block]:
    """One block per sentence. One span per back hour. An empty rest stays on the span."""
    turns = find(messages, q=q, hold_ms=hold_ms, tick=tick)
    sentences = list(atoms()) + list(depth_one())
    names = [render(sentence) for sentence in sentences]
    queries = _queries(turns, hours, tick)
    columns = {name: [] for name in names}
    for at, _hour, _y, _turn in queries:
        visible = [message for message in messages if message.recv_ms <= at]
        visible.extend(past(turns, at, tick))
        for name, number in zip(names, sweep(sentences, visible, at)):
            columns[name].append(number)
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


def _queries(turns, hours: Hours, tick: float):
    found = []
    for turn in turns:
        hour = hours.bucket(turn.origin_at)
        if hour is None or hours.bucket(turn.confirmed) != hour:
            continue
        if hours.role(turn.origin_at) not in ("front", "back"):
            continue
        found.append((turn.origin_at, hour, (turn.price - turn.origin) / tick, turn))
    return found


def _slice(columns, queries, hour: tuple[int, int]) -> dict[str, list[float | None]]:
    keep = [index for index, (_, got, _, _) in enumerate(queries) if got == hour]
    return {name: [values[index] for index in keep] for name, values in columns.items()}


def _line(queries, columns, names: list[str], hour: tuple[int, int], steps: int, lr: float):
    rows = []
    for index, (_at, got, y, _turn) in enumerate(queries):
        if got != hour:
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
