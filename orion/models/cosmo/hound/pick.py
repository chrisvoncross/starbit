"""Der nächste Griff. Ein Strahl unter der Maske. Einmal am Ende der Vergleich, der ``ask`` setzt."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch

from orion.models.cosmo.grammar import Term, allows, from_tokens, opened, order, render, vocab
from orion.models.cosmo.hound.encode import mark, token_id
from orion.models.cosmo.mark import price as is_price
from orion.models.cosmo.trace.block import Block

_PRICE_HEAD = frozenset({"book", "depth", "deal", "ticker", "fair", "index", "origin", "hold", "extreme", "first", "gate"})


@dataclass(frozen=True)
class Choice:
    ask: bool
    term: Term | None
    tokens: tuple[str, ...]
    killed: str | None
    legal: float | None
    killed_logit: float | None
    gap: float | None


@dataclass(frozen=True)
class _Item:
    tokens: tuple[str, ...]
    slots: tuple[str, ...]
    logp: float
    legal: float
    killed_logit: float
    killed: str | None


def pick(score, dead: set[str] | None = None, beam: int = 4) -> Choice:
    """``score`` returns one pre-mask logit per grammar token. ``ask`` is not one of them."""
    if beam < 1:
        raise ValueError("the beam is declared")
    dead = dead or set()
    names = vocab()
    items = [_Item((), ("expr4",), 0.0, float("-inf"), float("-inf"), None)]
    for _ in range(64):
        if all(not item.slots for item in items):
            break
        grown: list[_Item] = []
        for item in items:
            if not item.slots:
                grown.append(item)
                continue
            logits = [float(value) for value in score(item.tokens)]
            if len(logits) != len(names):
                raise ValueError("one logit per token")
            place = item.slots[0]
            legal_at = [index for index, token in enumerate(names) if allows(place, token)]
            killed_at = [index for index in range(len(names)) if index not in set(legal_at)]
            legal = max((logits[index] for index in legal_at), default=float("-inf"))
            killed_logit = max((logits[index] for index in killed_at), default=float("-inf"))
            best_legal = max(item.legal, legal)
            best_killed = item.killed_logit
            killed_name = item.killed
            if killed_logit > best_killed and killed_at:
                best_killed = killed_logit
                killed_name = names[max(killed_at, key=lambda index: logits[index])]
            if not legal_at:
                continue
            peak = max(logits[index] for index in legal_at)
            weights = [math.exp(logits[index] - peak) for index in legal_at]
            total = sum(weights)
            for index, mass in zip(legal_at, weights):
                token = names[index]
                grown.append(
                    _Item(
                        item.tokens + (token,),
                        opened(place, token) + item.slots[1:],
                        item.logp + math.log(mass / total),
                        best_legal,
                        best_killed,
                        killed_name,
                    )
                )
        if not grown:
            break
        grown = [item for item in grown if item.slots or _fresh(item.tokens, dead)]
        if not grown:
            break
        grown.sort(key=lambda item: item.logp, reverse=True)
        items = grown[:beam]
    done = [item for item in items if not item.slots and _fresh(item.tokens, dead)]
    if not done:
        return Choice(False, None, (), None, None, None, None)
    best = max(done, key=lambda item: item.logp)
    term = from_tokens(best.tokens)
    if best.killed_logit > best.legal:
        gap = best.killed_logit - best.legal
        return Choice(True, term, best.tokens, best.killed, best.legal, best.killed_logit, gap)
    return Choice(False, term, best.tokens, None, None, None, None)


def draw(score, price: bool = False) -> Term | None:
    """One sentence from the distribution. ``price`` keeps the sentence a price."""
    names = vocab()
    tokens: list[str] = []
    slots = [("expr4", price)]
    for _ in range(64):
        if not slots:
            break
        place, need = slots.pop(0)
        logits = [float(value) for value in score(tuple(tokens))]
        if len(logits) != len(names):
            raise ValueError("one logit per token")
        legal = _legal(names, place, need, logits)
        if not legal:
            return None
        peak = max(logits[index] for index in legal)
        weights = [math.exp(logits[index] - peak) for index in legal]
        chosen = random.choices(legal, weights=weights, k=1)[0]
        token = names[chosen]
        tokens.append(token)
        slots = list(_follow(token, place, need)) + slots
    if slots:
        return None
    try:
        return from_tokens(tuple(tokens))
    except ValueError:
        return None


def price_draw(score) -> Term | None:
    """One price sentence from the distribution. The hit rule has not seen it."""
    return draw(score, price=True)


def sentence_slots(tokens: tuple[str, ...], price: bool = False) -> tuple[tuple[str, bool], ...] | None:
    """The slot of each token. ``None`` when the walk does not match."""
    names = vocab()
    slots = [("expr4", price)]
    found: list[tuple[str, bool]] = []
    for token in tokens:
        if token not in names or not slots:
            return None
        place, need = slots.pop(0)
        if token not in {names[index] for index in _legal(names, place, need, [0.0] * len(names))}:
            return None
        found.append((place, need))
        slots = list(_follow(token, place, need)) + slots
    if slots:
        return None
    return tuple(found)


def price_slots(tokens: tuple[str, ...]) -> tuple[tuple[str, bool], ...] | None:
    """The slot of each token in a price draw. ``None`` when the walk does not match."""
    return sentence_slots(tokens, True)


def price_mask(place: str, need: bool, size: int) -> list[bool]:
    """Which vocab entries can stand in this slot of a price draw."""
    names = vocab()
    if size != len(names):
        raise ValueError("one logit per token")
    return [index in set(_legal(names, place, need, [0.0] * size)) for index in range(size)]


def _legal(names: tuple[str, ...], place: str, need: bool, logits: list[float]) -> list[int]:
    legal = []
    for index, token in enumerate(names):
        if not allows(place, token):
            continue
        if need and place.startswith("expr") and token not in _PRICE_HEAD:
            continue
        if not math.isfinite(logits[index]):
            continue
        legal.append(index)
    return legal


def _follow(token: str, place: str, need: bool) -> tuple[tuple[str, bool], ...]:
    slots = opened(place, token)
    if token == "gate":
        return ((slots[0], False), (slots[1], need))
    if need and token in ("hold", "extreme", "first"):
        return tuple((slot, slot.startswith("expr")) for slot in slots)
    return tuple((slot, False) for slot in slots)


def draw_group(net, context, size: int, chain: int, gaze=None) -> list[tuple[list[Term], list[Term] | None]]:
    """``size`` chains from one stand. A chain that does not finish three prices returns no prices."""
    if size < 1 or chain < 1:
        raise ValueError("the group and the chain are declared")
    seen = net.see(*gaze) if gaze is not None else None
    past = net.remember(list(context), seen)
    check = mark("check")
    stands, logits = net.push_many([past for _ in range(size)], [check] * size)
    walks = [_Walk(past, stand, logit) for stand, logit in zip(stands, logits)]
    limit = size * (chain + 3) * 64
    for _step in range(limit):
        if all(walk.mode == "stop" for walk in walks):
            break
        opening = [walk for walk in walks if walk.opening]
        if opening:
            opened_stands, opened_logits = net.push_many([walk.past for walk in opening], [check] * len(opening))
            for walk, stand, logit in zip(opening, opened_stands, opened_logits):
                walk.stand = stand
                walk.logits = logit
                walk.opening = False
            continue
        active = [walk for walk in walks if walk.mode != "stop" and walk.slots and walk.steps < 64]
        if not active:
            for walk in walks:
                if walk.mode != "stop" and walk.slots:
                    _drop(walk, chain)
            break
        taken = []
        ids = []
        for walk in active:
            place, need = walk.slots.pop(0)
            chosen = _take(walk.logits, place, need)
            walk.steps += 1
            if chosen is None:
                _drop(walk, chain)
                continue
            walk.tokens.append(chosen)
            walk.slots = list(_follow(chosen, place, need)) + walk.slots
            if walk.slots:
                taken.append(walk)
                ids.append(token_id(chosen))
        if taken:
            moved, outs = net.push_many([walk.stand for walk in taken], ids)
            for walk, stand, logit in zip(taken, moved, outs):
                walk.stand = stand
                walk.logits = logit
        for walk in active:
            if walk.mode == "stop" or walk.slots:
                if walk.mode != "stop" and walk.steps >= 64 and walk.slots:
                    _drop(walk, chain)
                continue
            _seal(net, context, walk, chain)
    return [(walk.thought, None if walk.short else walk.prices) for walk in walks]


class _Walk:
    def __init__(self, past, stand, logits) -> None:
        self.past = past
        self.stand = stand
        self.logits = logits
        self.slots = [("expr4", False)]
        self.tokens = []
        self.steps = 0
        self.thought = []
        self.prices = []
        self.blocks = []
        self.mode = "thought"
        self.short = False
        self.opening = False


def _take(logits: torch.Tensor, place: str, need: bool) -> str | None:
    names = vocab()
    raw = [float(value) for value in logits.detach()]
    if len(raw) != len(names):
        raise ValueError("one logit per token")
    legal = _legal(names, place, need, raw)
    if not legal:
        return None
    peak = max(raw[index] for index in legal)
    weights = [math.exp(raw[index] - peak) for index in legal]
    return names[random.choices(legal, weights=weights, k=1)[0]]


def _drop(walk: _Walk, chain: int) -> None:
    walk.tokens = []
    walk.steps = 0
    walk.slots = []
    if walk.mode == "thought":
        _prices(walk, chain)
        return
    walk.short = True
    walk.prices = []
    walk.mode = "stop"


def _prices(walk: _Walk, chain: int) -> None:
    del chain
    walk.mode = "price"
    walk.tokens = []
    walk.steps = 0
    walk.slots = [("expr4", True)]
    walk.opening = True


def _seal(net, context, walk: _Walk, chain: int) -> None:
    try:
        term = from_tokens(tuple(walk.tokens))
    except ValueError:
        _drop(walk, chain)
        return
    if walk.mode == "price" and not is_price(term):
        walk.short = True
        walk.prices = []
        walk.mode = "stop"
        walk.slots = []
        return
    block = Block((), "learn", None, (), tuple(walk.tokens), (), None, False, None, None, None, None)
    walk.past = net.close(walk.past, list(context) + walk.blocks, block)
    walk.blocks.append(block)
    walk.tokens = []
    walk.steps = 0
    if walk.mode == "thought":
        walk.thought.append(term)
        if len(walk.thought) >= chain:
            _prices(walk, chain)
        else:
            walk.slots = [("expr4", False)]
            walk.opening = True
        return
    walk.prices.append(term)
    if len(walk.prices) >= 3:
        walk.mode = "stop"
        walk.slots = []
        return
    walk.slots = [("expr4", True)]
    walk.opening = True


def _fresh(tokens: tuple[str, ...], dead: set[str]) -> bool:
    try:
        name = render(order(from_tokens(tokens)))
    except ValueError:
        return False
    return name not in dead
