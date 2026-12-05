"""Die Faltung. Ein Griff trägt einen Körper. Ein Name ohne Körper faltet nichts."""

from __future__ import annotations

from orion.models.cosmo.grammar import Term, admit, admit_body


def abbreviation(name: str, sentence: Term) -> None:
    admit(name, sentence)


def body(name: str, source: str) -> None:
    admit_body(name, source)
