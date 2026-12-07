"""Der nächste Griff. Ein Strahl unter der Maske. Einmal am Ende der Vergleich, der ``ask`` setzt."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from orion.models.cosmo.grammar import Term, allows, from_tokens, opened, order, render, vocab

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


def _fresh(tokens: tuple[str, ...], dead: set[str]) -> bool:
    try:
        name = render(order(from_tokens(tokens)))
    except ValueError:
        return False
    return name not in dead
