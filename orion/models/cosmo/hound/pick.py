"""Der nächste Griff. Ein Strahl unter der Maske. Einmal am Ende der Vergleich, der ``ask`` setzt."""

from __future__ import annotations

import math
from dataclasses import dataclass

from orion.models.cosmo.grammar import Term, allows, from_tokens, opened, order, render, vocab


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


def _fresh(tokens: tuple[str, ...], dead: set[str]) -> bool:
    try:
        name = render(order(from_tokens(tokens)))
    except ValueError:
        return False
    return name not in dead
