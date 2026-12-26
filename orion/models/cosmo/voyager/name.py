"""Nennung. Entry und Stop, oder Schweigen. Dieselbe Sicht, dieselbe Aufgabe."""

from __future__ import annotations

import torch

from orion.models.cosmo.config import BATCH, LEAD_MS
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.net.net import Net, mixed
from orion.models.cosmo.sight.look import attach, collate, look, visible_move
from orion.models.cosmo.task.mark import hit, ordered, rest, sell, tick_at
from orion.models.cosmo.task.turn import Turn, held
from orion.models.cosmo.voyager.search import as_pool, consider, read_candidates


ACTS = ("sit", "ask", "name")


def speak(net: Net, tape: Tape, t: int, kept=(), memory=None) -> dict:
    """One living stamp. The net chooses sit, ask, or name. The coming turn stays hidden."""
    return speak_many(net, ((tape, t, kept, memory),))[0]


def speak_many(net: Net, items) -> list[dict]:
    """One GPU forward for many living stamps. One host read after the batch."""
    rows = list(items)
    if not rows:
        return []
    prepared = []
    sights = []
    for item in rows:
        tape, t, kept = item[0], item[1], item[2]
        memory = item[3]
        pool = as_pool(kept)
        names = pool.names
        sight = attach(look(tape, t, names), memory)
        prepared.append((tape, int(t), pool, names, sight, memory))
        sights.append(sight)
    action_ids, offsets, memories = _forward_many(net, sights, write=True)
    out = []
    asked = []
    for index, (tape, t, pool, names, first, memory) in enumerate(prepared):
        action = ACTS[int(action_ids[index])]
        written = _pair(first, offsets[index])
        row = {
            "stamp": t,
            "chose": action,
            "action": action,
            "pair": written if action == "name" else None,
            "written": written,
            "kept": pool,
            "kept_now": None,
            "reading": None,
            "sight": first,
            "first": first,
            "tape": tape,
            "names": names,
            "memory": memories[index],
        }
        if action == "ask":
            asked.append(row)
        out.append(row)
    if asked:
        _finish_asks(net, asked)
    for row in out:
        row.pop("tape", None)
        row.pop("names", None)
        if row["action"] == "sit":
            row["pair"] = None
    return out


def price_many(net: Net, items) -> list[tuple[float, float] | None]:
    """Written entry and stop for many sights. One host read after each BATCH forward."""
    sights = []
    for item in items:
        tape, t, kept = item[0], item[1], item[2]
        memory = item[3]
        sights.append(attach(look(tape, int(t), as_pool(kept).names), memory))
    if not sights:
        return []
    _actions, offsets, _memories = _forward_many(net, sights, write=False)
    return [_pair(sight, offsets[index]) for index, sight in enumerate(sights)]


def _forward_many(net: Net, sights, write: bool):
    device = next(net.parameters()).device
    action_ids = []
    offsets = []
    memories = []
    for start in range(0, len(sights), BATCH):
        packed = collate(sights[start:start + BATCH], device)
        with torch.inference_mode(), mixed():
            if write:
                _logits, heads, prices, memory = net.carry(packed)
                memories.extend(memory[index].detach() for index in range(memory.shape[0]))
            else:
                _logits, heads, prices = net(packed)
            action_ids.append(heads.argmax(dim=-1).detach().cpu())
            offsets.append(prices.float().detach().cpu())
    return torch.cat(action_ids), torch.cat(offsets), memories


def _finish_asks(net: Net, asked: list[dict]) -> None:
    """After a batch ask, read the kept sentence and name once more."""
    jobs = []
    for row in asked:
        reading, heard = _best(net, row["tape"], row["stamp"], row["names"], read_candidates(net, row["tape"], row["stamp"], row["names"], row["memory"]), None, None, row["written"], row["memory"])
        row["reading"] = reading
        row["heard"] = heard
        jobs.append((row["tape"], row["stamp"], heard, row["memory"]))
    sights = [attach(look(tape, t, kept), memory) for tape, t, kept, memory in jobs]
    action_ids, offsets, memories = _forward_many(net, sights, write=True)
    for index, row in enumerate(asked):
        action = ACTS[int(action_ids[index])]
        sight = sights[index]
        written = _pair(sight, offsets[index])
        row["action"] = action
        row["pair"] = None if action == "sit" else written
        row["sight"] = attach(sight, row["memory"])
        row["memory"] = memories[index]


def settle(net: Net, tape: Tape, t: int, kept, path, turn: Turn, memory=None) -> dict:
    """After confirmation. Score readings against the closed turn. The living name stays."""
    pool = as_pool(kept)
    names = pool.names
    first = attach(look(tape, t, names), memory)
    written = price_many(net, ((tape, t, names, memory),))[0]
    reading, heard = _best(net, tape, t, names, read_candidates(net, tape, t, names, memory), path, turn, written, memory)
    high = sell(turn)
    tick = tick_at(tape, t)
    before = _score(path, t, written, turn, high, tick)
    trial = pool.trial if pool.trial is not None else reading
    jobs = []
    if trial is not None:
        trial_names = names if trial in names else names + (trial,)
        jobs.append((tape, t, trial_names, memory))
    leave_names = [tuple(item for item in names if item != name) for name in names]
    jobs.extend((tape, t, rest_names, memory) for rest_names in leave_names)
    priced = price_many(net, jobs)
    after = before if trial is None else _score(path, t, priced[0], turn, high, tick)
    leave = {}
    offset = 0 if trial is None else 1
    for name, rest_names in zip(names, leave_names):
        leave[name] = _score(path, t, priced[offset], turn, high, tick)
        offset += 1
    held_pool, kept_now = consider(pool, trial, before, after, leave)
    heard = held_pool.names if held_pool.trial is None else held_pool.names + (held_pool.trial,)
    return {
        "kept": held_pool,
        "kept_now": kept_now,
        "reading": reading,
        "sight": attach(look(tape, t, heard), memory),
        "first": first,
    }


def standing(names, turn: Turn) -> dict | None:
    """The last name that still stood at the deadline. A later name cannot replace it."""
    held_names = [row for row in names or () if held(turn, int(row["stamp"]))]
    if held_names:
        return held_names[-1]
    return None if not names else names[-1]


def carry(rows, turn: Turn):
    """Keep stamps from the closed extreme onward. They belong to the next run."""
    kept = []
    for row in rows or ():
        stamp = int(row["stamp"]) if isinstance(row, dict) else int(row)
        if stamp >= turn.at:
            kept.append(row)
    return kept


def judge(path, turn: Turn, pending: dict | None, tape: Tape) -> dict:
    """Score the open name against the confirmed turn. Late names miss."""
    high = sell(turn)
    stamp = None if pending is None else int(pending["stamp"])
    pair = None if pending is None else pending.get("pair")
    entry = None if pair is None else pair[0]
    stop = None if pair is None else pair[1]
    tick = None if stamp is None else tick_at(tape, stamp)
    nameable = stamp is not None and held(turn, stamp)
    hit_now = bool(
        pair is not None
        and stamp is not None
        and hit(path, stamp, pair[0], pair[1], turn.at, turn.confirmed, high, LEAD_MS, turn.origin_at, tick)
    )
    side_now = None if pair is None else ((pair[1] > pair[0]) == high)
    rest_now = 3.0 if stamp is None else rest(path, stamp, entry, stop, turn.at, turn.confirmed, high, LEAD_MS, turn.origin_at, tick)
    seen = {} if stamp is None else visible_move(tape, stamp)
    return {
        "stamp": stamp,
        "chose": None if pending is None else pending.get("chose"),
        "reading": None if pending is None else pending.get("reading"),
        "kept_now": None,
        "action": "sit" if pair is None else "name",
        "entry": entry,
        "stop": stop,
        "book": None if pending is None else pending.get("book"),
        "scale": None if pending is None else pending.get("scale"),
        "nameable": bool(nameable),
        "hit": hit_now,
        "side": side_now,
        "rest": rest_now,
        "high": high,
        "model_sell": None if pair is None else pair[1] > pair[0],
        "window_n": seen.get("window_n"),
        "window_ms": seen.get("window_ms"),
        "path_n": seen.get("path_n"),
        "path_first": seen.get("path_first"),
        "path_last": seen.get("path_last"),
        "drift": seen.get("drift"),
        "heading": seen.get("heading"),
        "last_side": seen.get("last_side"),
        "mid_drift": seen.get("mid_drift"),
    }


def act(net: Net, tape: Tape, t: int, kept=(), memory=None) -> str:
    return speak(net, tape, t, kept, memory)["action"]


def _best(net, tape, t, names, candidates, path, turn, written, memory=None):
    """The candidate that lowers rest. Without a closed turn the first readable candidate stays unused until asked."""
    if not candidates:
        return None, names
    if path is None or turn is None:
        reading = candidates[0]
        return reading, names if reading in names else names + (reading,)
    high = sell(turn)
    tick = tick_at(tape, t)
    base = _score(path, t, written, turn, high, tick)
    tried = None
    tried_score = None
    heard = names
    priced = price_many(net, [(tape, t, names if candidate in names else names + (candidate,), memory) for candidate in candidates])
    for candidate, written_now in zip(candidates, priced):
        used = names if candidate in names else names + (candidate,)
        score = _score(path, t, written_now, turn, high, tick)
        if tried is None or score < tried_score:
            tried = candidate
            tried_score = score
        if score < base:
            heard = used
            base = score
    return tried, heard


def _score(path, t, written, turn, high, tick) -> float:
    entry = None if written is None else written[0]
    stop = None if written is None else written[1]
    return rest(path, t, entry, stop, turn.at, turn.confirmed, high, LEAD_MS, turn.origin_at, tick)


def _pair(sight, offset) -> tuple[float, float] | None:
    book = sight.book
    scale = sight.scale
    if book is None or scale is None or scale <= 0:
        return None
    entry = float(book) + float(offset[0]) * float(scale)
    stop = float(book) + float(offset[1]) * float(scale)
    if not ordered(entry, stop, stop > entry):
        return None
    return entry, stop
