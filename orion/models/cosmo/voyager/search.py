"""Voyager ruft Lesarten. Der Leser rechnet. rest() behält, ersetzt oder streicht."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from orion.models.cosmo.config import CANDIDATES, DEPTH, POOL, SEEK_TURNS, TRAIL
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.net.net import Net, best_legal, mixed
from orion.models.cosmo.read.grammar import (
    COLUMNS,
    STREAMS,
    Term,
    allows,
    depth,
    from_tokens,
    mask_bits,
    opened,
    order,
    parse,
    render,
    token_id,
    tokens,
    vocab,
)
from orion.models.cosmo.read.interpret import at
from orion.models.cosmo.sight.look import attach, look, to_device


PLACES = tuple(f"expr{rest}" for rest in range(DEPTH + 1)) + ("relation", "side", "clock")
PLACE_ID = {name: index for index, name in enumerate(PLACES)}
MAX_OPEN = 5
STACK = TRAIL + DEPTH + 8


@dataclass
class Pool:
    """Admitted readings of one symbol, plus one trial under the paired gate."""

    names: tuple[str, ...] = ()
    trial: str | None = None
    help: int = 0
    harm: int = 0
    seen: int = 0
    drop_help: dict[str, int] = field(default_factory=dict)
    drop_harm: dict[str, int] = field(default_factory=dict)
    drop_seen: dict[str, int] = field(default_factory=dict)

    def dump(self) -> dict:
        return {
            "names": list(self.names),
            "trial": self.trial,
            "help": self.help,
            "harm": self.harm,
            "seen": self.seen,
            "drop_help": dict(self.drop_help),
            "drop_harm": dict(self.drop_harm),
            "drop_seen": dict(self.drop_seen),
        }


def as_pool(held) -> Pool:
    """A pool, a dump, or the old name tuple."""
    if isinstance(held, Pool):
        return held
    if isinstance(held, dict):
        return Pool(
            names=tuple(held.get("names") or ()),
            trial=held.get("trial"),
            help=int(held.get("help") or 0),
            harm=int(held.get("harm") or 0),
            seen=int(held.get("seen") or 0),
            drop_help={str(key): int(value) for key, value in (held.get("drop_help") or {}).items()},
            drop_harm={str(key): int(value) for key, value in (held.get("drop_harm") or {}).items()},
            drop_seen={str(key): int(value) for key, value in (held.get("drop_seen") or {}).items()},
        )
    if held is None:
        return Pool()
    return Pool(names=tuple(held))


def read_sentence(net: Net, tape: Tape, t: int, kept: tuple[str, ...] = (), memory=None) -> str | None:
    """The best legal reading under the mask. Silence is allowed."""
    device = next(net.parameters()).device
    sight = to_device(attach(look(tape, t, kept), memory), device)
    names = vocab()
    table = _gpu_grammar(names, device)
    prefix = torch.zeros(TRAIL, dtype=torch.long, device=device)
    stack = torch.zeros(STACK, dtype=torch.long, device=device)
    stack[0] = PLACE_ID[f"expr{DEPTH}"]
    length = torch.ones((), dtype=torch.long, device=device)
    with torch.inference_mode(), mixed():
        for written in range(TRAIL):
            if int(length) == 0:
                break
            place = stack[(length - 1).clamp(min=0)]
            logits, _act, _price = net(sight, None if written == 0 else prefix[:written])
            legal = table["legal"].index_select(0, place.view(1))[0]
            choice = best_legal(logits[0], legal)
            prefix[written] = choice + 1
            opened_n = table["open_n"][place, choice]
            opened = table["open_id"][place, choice]
            nxt = length - 1
            for slot in range(MAX_OPEN):
                take = opened_n > slot
                stack[nxt + slot] = torch.where(take, opened[(opened_n - 1 - slot).clamp(min=0)], stack[nxt + slot])
            length = nxt + opened_n
    ids = [index for index in prefix.tolist() if index]
    if not ids or int(length) != 0:
        return None
    tokens_out = tuple(names[index - 1] for index in ids)
    if tokens_out == ("sit",):
        return None
    try:
        sentence = order(from_tokens(tokens_out))
    except (ValueError, IndexError):
        return None
    return render(sentence)


def grow(names: tuple[str, ...]) -> tuple[str, ...]:
    """Legal mutations and combinations of the open seeds. DEPTH rejects a deeper sentence."""
    found: list[str] = []
    nodes = []
    for name in names:
        try:
            nodes.append(parse(name))
        except ValueError:
            continue
    for node in nodes:
        for grip in ("log", "root", "not"):
            _take(found, Term(grip, (node,)))
        for side in ("above", "below"):
            _take(found, Term("hold", (node, side)))
    for index, left in enumerate(nodes):
        for right in nodes[index + 1 :]:
            for grip in ("plus", "distance", "product"):
                _take(found, order(Term(grip, (left, right))))
            for word in ("difference", "ratio"):
                _take(found, Term("relation", (left, right, word)))
    return tuple(found)


def read_candidates(net: Net, tape: Tape, t: int, kept: tuple[str, ...] = (), memory=None) -> tuple[str, ...]:
    """Mutations and combinations of the open seeds. At least CANDIDATES readable readings, even when the net is silent."""
    found: list[str] = []
    first = read_sentence(net, tape, t, kept, memory)
    _offer(found, first, tape, t)
    seeds = list(_seeds(kept, first, tape, t))
    _offer_many(found, tuple(seeds), tape, t)
    _offer_many(found, grow(tuple(seeds)), tape, t)
    while len(found) < CANDIDATES:
        leaf = _next_leaf(tuple(seeds), tape, t)
        if leaf is None:
            break
        seeds.append(leaf)
        _offer(found, leaf, tape, t)
        _offer_many(found, grow(tuple(seeds)), tape, t)
    return tuple(found)


def _leaves() -> tuple[str, ...]:
    return STREAMS + tuple(COLUMNS) + ("book", "direction")


def _next_leaf(seeds: tuple[str, ...], tape: Tape, t: int) -> str | None:
    """The next readable leaf that is not already an open seed."""
    for leaf in _leaves():
        if leaf not in seeds and _readable(leaf, tape, t):
            return leaf
    return None


def _seeds(held: tuple[str, ...], extra: str | None, tape: Tape, t: int) -> tuple[str, ...]:
    """Open readings, plus readable leaves until two seeds can be read."""
    seeds: list[str] = []
    for name in held + ((extra,) if extra else ()):
        if name and name not in seeds:
            seeds.append(name)
    while sum(1 for name in seeds if _readable(name, tape, t)) < 2:
        leaf = _next_leaf(tuple(seeds), tape, t)
        if leaf is None:
            break
        seeds.append(leaf)
    return tuple(seeds)


def teach(net: Net, sight, name: str, device) -> torch.Tensor:
    """Token loss of one kept reading. The mask stays the grammar."""
    names = vocab()
    written = tokens(parse(name))
    table = _gpu_grammar(names, device)
    slots = [f"expr{DEPTH}"]
    loss = sight.task.new_zeros(())
    n = 0
    prefix: list[int] = []
    for token in written:
        held = None if not prefix else torch.tensor(prefix, dtype=torch.long, device=device)
        logits, _act, _price = net(sight, held)
        place = PLACE_ID[slots[0]]
        legal = table["legal"][place]
        target = torch.tensor([names.index(token)], dtype=torch.long, device=device)
        masked = logits[0].masked_fill(~legal, float("-inf"))
        loss = loss + torch.nn.functional.cross_entropy(masked.unsqueeze(0), target)
        n += 1
        prefix.append(token_id(token))
        slots = list(opened(slots[0], token)) + slots[1:]
        if not slots:
            break
    if n == 0:
        return loss
    return loss / n


def consider(pool: Pool, trial: str | None, before: float, after: float, leave: dict[str, float]) -> tuple[Pool, str | None]:
    """Score the trial and each kept reading over SEEK_TURNS. Admit, replace, or drop by the paired gate."""
    held = Pool(
        names=pool.names,
        trial=pool.trial,
        help=pool.help,
        harm=pool.harm,
        seen=pool.seen,
        drop_help=dict(pool.drop_help),
        drop_harm=dict(pool.drop_harm),
        drop_seen=dict(pool.drop_seen),
    )
    admitted = None
    if held.trial is None and trial is not None and trial not in held.names and after < before:
        held.trial = trial
        held.help = 0
        held.harm = 0
        held.seen = 0
    if held.trial is not None:
        held.seen += 1
        if after < before:
            held.help += 1
        elif after > before:
            held.harm += 1
        if held.seen >= SEEK_TURNS:
            if held.help > held.harm:
                held, admitted = _admit(held, held.trial, leave)
            held.trial = None
            held.help = 0
            held.harm = 0
            held.seen = 0
    for name in held.names:
        without = leave.get(name)
        if without is None:
            continue
        seen = held.drop_seen.get(name, 0) + 1
        help_n = held.drop_help.get(name, 0)
        harm_n = held.drop_harm.get(name, 0)
        if without > before:
            help_n += 1
        elif without < before:
            harm_n += 1
        held.drop_seen[name] = seen
        held.drop_help[name] = help_n
        held.drop_harm[name] = harm_n
        if seen >= SEEK_TURNS and harm_n > help_n:
            held.names = tuple(item for item in held.names if item != name)
            held.drop_seen.pop(name, None)
            held.drop_help.pop(name, None)
            held.drop_harm.pop(name, None)
    return held, admitted


def _admit(pool: Pool, name: str, leave: dict[str, float]) -> tuple[Pool, str | None]:
    if name in pool.names:
        return pool, None
    if len(pool.names) < POOL:
        pool.names = pool.names + (name,)
        return pool, name
    weakest = None
    weakest_score = None
    for item in pool.names:
        score = leave.get(item)
        if score is None:
            continue
        if weakest_score is None or score < weakest_score:
            weakest = item
            weakest_score = score
    if weakest is None:
        return pool, None
    pool.names = tuple(item for item in pool.names if item != weakest) + (name,)
    pool.drop_seen.pop(weakest, None)
    pool.drop_help.pop(weakest, None)
    pool.drop_harm.pop(weakest, None)
    return pool, name


def _take(found: list[str], node: Term) -> None:
    try:
        written = order(node)
        if depth(written) > DEPTH:
            return
        if len(tokens(written)) > TRAIL:
            return
        name = render(written)
    except ValueError:
        return
    if name not in found:
        found.append(name)


def _readable(name: str, tape: Tape, t: int) -> bool:
    try:
        return at(parse(name), tape, t) is not None
    except ValueError:
        return False


def _offer(found: list[str], name: str | None, tape: Tape, t: int) -> None:
    if name is None or name in found:
        return
    if _readable(name, tape, t):
        found.append(name)


def _offer_many(found: list[str], names: tuple[str, ...], tape: Tape, t: int) -> None:
    for name in names:
        _offer(found, name, tape, t)


_GPU: dict[tuple, dict[str, torch.Tensor]] = {}


def _gpu_grammar(names: tuple[str, ...], device) -> dict[str, torch.Tensor]:
    key = (names, str(device))
    hit = _GPU.get(key)
    if hit is not None:
        return hit
    bits = mask_bits()
    legal_rows = []
    for rest in range(DEPTH + 1):
        legal_rows.append(bits[0][rest])
    legal_rows.append(bits[1][0])
    legal_rows.append(bits[2][0])
    legal_rows.append(bits[3][0])
    open_n = torch.zeros(len(PLACES), len(names), dtype=torch.long, device=device)
    open_id = torch.zeros(len(PLACES), len(names), MAX_OPEN, dtype=torch.long, device=device)
    for place_id, place in enumerate(PLACES):
        for token_id_, token in enumerate(names):
            if not allows(place, token):
                continue
            slots = opened(place, token)
            if len(slots) > MAX_OPEN:
                raise RuntimeError("a grip opens more slots than the grammar table")
            open_n[place_id, token_id_] = len(slots)
            for slot_id, slot in enumerate(slots):
                open_id[place_id, token_id_, slot_id] = PLACE_ID[slot]
    table = {
        "legal": torch.tensor(legal_rows, dtype=torch.bool, device=device),
        "open_n": open_n,
        "open_id": open_id,
    }
    _GPU[key] = table
    return table
