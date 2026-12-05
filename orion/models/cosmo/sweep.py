"""Ein Durchgang. Viele Sätze, eine Sortierung, dieselbe Zahl wie die Ausführung."""

from __future__ import annotations

from orion.models.cosmo.grammar import Term
from orion.models.cosmo.interpret import Message, interpret, numbers


def sweep(sentences: list[Term], messages: list[Message], t: int) -> list[float | None]:
    got = numbers(sentences, messages, t)
    if len(sentences) == 1 and got[0] != interpret(sentences[0], messages, t):
        raise ValueError("one pass and one sentence disagree")
    return got
