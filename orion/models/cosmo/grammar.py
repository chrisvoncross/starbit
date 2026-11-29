"""Die Grammatik. Sie nennt die Griffe, aus denen eine Lesart gebaut werden darf. Sie schätzt keinen Preis."""

from __future__ import annotations

from dataclasses import dataclass

GRIPS = ("plus", "distance", "product", "book", "relation", "time", "count", "sum", "extreme", "not", "gate")
STREAMS = ("depth", "deal", "ticker", "fair", "index", "funding", "turn", "origin", "scale")
_WORDS = ("difference", "ratio", "above", "below")


@dataclass(frozen=True)
class Term:
    grip: str
    args: tuple[Term | str, ...] = ()

    def __post_init__(self) -> None:
        if self.grip == "leaf":
            if len(self.args) != 1 or self.args[0] not in STREAMS:
                raise ValueError("not a stream")
            return
        if self.grip not in GRIPS:
            raise ValueError("not a grip")
        if self.grip == "book":
            if self.args:
                raise ValueError("book takes nothing")
            return
        if self.grip in ("plus", "distance", "product", "gate"):
            if not _terms(self.args, 2):
                raise ValueError("two sentences")
            return
        if self.grip == "not":
            if not _terms(self.args, 1):
                raise ValueError("not takes one sentence")
            return
        if self.grip == "time":
            if len(self.args) not in (1, 2) or not _terms(self.args, len(self.args)):
                raise ValueError("time takes one age or two orders")
            return
        if self.grip == "relation":
            if len(self.args) != 3 or not _terms(self.args[:2], 2) or self.args[2] not in ("difference", "ratio"):
                raise ValueError("a relation is a difference or a ratio")
            return
        if self.grip == "sum":
            if len(self.args) != 2 or not _terms(self.args, 2) or self.args[1].grip != "time":
                raise ValueError("a sum needs a clock")
            return
        if self.grip in ("count", "extreme"):
            if not _terms((self.args[0],), 1) or len(self.args) != 3 or self.args[1] not in ("above", "below"):
                raise ValueError("a side and a clock")
            since = self.args[2]
            if not isinstance(since, Term) or since.grip != "time":
                raise ValueError("a side and a clock")
            return
        raise ValueError("not a grip")


def render(node: Term) -> str:
    if node.grip == "leaf":
        return str(node.args[0])
    if not node.args:
        return node.grip
    parts = [render(arg) if isinstance(arg, Term) else str(arg) for arg in node.args]
    return node.grip + "(" + ",".join(parts) + ")"


def parse(text: str) -> Term:
    node, pos = _parse(text, 0)
    if pos != len(text):
        raise ValueError("a reading name is a sentence")
    return node


def _terms(args: tuple[Term | str, ...], count: int) -> bool:
    return len(args) == count and all(isinstance(arg, Term) for arg in args)


def _parse(text: str, pos: int) -> tuple[Term, int]:
    name, pos = _word(text, pos)
    if pos < len(text) and text[pos] == "(":
        pos += 1
        args: list[Term | str] = []
        if pos >= len(text) or text[pos] != ")":
            while True:
                arg, pos = _parse_arg(text, pos)
                args.append(arg)
                if pos < len(text) and text[pos] == ",":
                    pos += 1
                    continue
                break
        if pos >= len(text) or text[pos] != ")":
            raise ValueError("a reading name is a sentence")
        return Term(name, tuple(args)), pos + 1
    if name == "book":
        return Term("book"), pos
    if name in STREAMS:
        return Term("leaf", (name,)), pos
    raise ValueError("a reading name is a sentence")


def _parse_arg(text: str, pos: int) -> tuple[Term | str, int]:
    name, end = _word(text, pos)
    if name in _WORDS and (end >= len(text) or text[end] != "("):
        return name, end
    return _parse(text, pos)


def _word(text: str, pos: int) -> tuple[str, int]:
    start = pos
    while pos < len(text) and text[pos].isalpha():
        pos += 1
    if pos == start:
        raise ValueError("a reading name is a sentence")
    return text[start:pos], pos
