"""Die Zahlen der Blöcke als Tensoren. Fehlendes bleibt eine Marke."""

from __future__ import annotations

import torch
from torch import Tensor

from orion.models.cosmo.grammar import vocab
from orion.models.cosmo.trace.block import Block

_EXTRA = ("missing", "learn", "check", "kept", "dead", "none", "ask", "quiet", "pad")


def size() -> int:
    return len(_EXTRA) + len(vocab())


def mark(name: str) -> int:
    return _EXTRA.index(name)


def token_id(token: str) -> int:
    if token not in vocab():
        raise ValueError("not a grip")
    return len(_EXTRA) + vocab().index(token)


def sequence(blocks: list[Block], prefix: tuple[str, ...] = (), origin: str = "") -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Ids, values, missing flags, and the attention mask. True means the row may read the column."""
    ids: list[int] = []
    held: list[tuple[int, float | None]] = []
    blocks_at: list[dict[str, list[int]]] = []
    for block in blocks:
        origin_at = [len(ids)]
        ids.append(mark("learn" if block.origin == "learn" else "check"))
        sentence = []
        for token in block.sentence:
            sentence.append(len(ids))
            ids.append(token_id(token) if token in vocab() else mark("missing"))
        spans = []
        notes = block.spans or ()
        if not notes:
            notes = ()
        for note in notes:
            for number in (note.score, note.residual):
                spans.append(len(ids))
                ids.append(mark("quiet"))
                held.append((len(ids) - 1, number))
        if not spans:
            spans.append(len(ids))
            ids.append(mark("missing"))
            held.append((len(ids) - 1, None))
        verdict = [len(ids)]
        if block.ask:
            ids.append(mark("ask"))
        elif block.verdict == "kept":
            ids.append(mark("kept"))
        elif block.verdict == "dead":
            ids.append(mark("dead"))
        else:
            ids.append(mark("none"))
        blocks_at.append({"origin": origin_at, "sentence": sentence, "after": spans + verdict})
    prefix_at = []
    if origin:
        prefix_at.append(len(ids))
        ids.append(mark(origin))
    for token in prefix:
        prefix_at.append(len(ids))
        ids.append(token_id(token))
    if not ids:
        ids = [mark("pad")]
        prefix_at = [0]
    length = len(ids)
    allowed = torch.zeros(length, length, dtype=torch.bool)
    past_end = 0
    for block in blocks_at:
        origin = block["origin"]
        sentence = block["sentence"]
        after = block["after"]
        whole = origin + sentence + after
        _see_past(allowed, sentence, past_end)
        _see_all(allowed, sentence, origin)
        _see_earlier(allowed, sentence, sentence)
        _see_past(allowed, origin + after, past_end)
        _see_earlier(allowed, origin + after, whole)
        if whole:
            past_end = whole[-1] + 1
    _see_past(allowed, prefix_at, past_end)
    _see_earlier(allowed, prefix_at, prefix_at)
    values = torch.zeros(1, length)
    missing = torch.zeros(1, length, dtype=torch.bool)
    known = {pos: number for pos, number in held if number is not None}
    for pos, number in held:
        if number is None:
            missing[0, pos] = True
            continue
        seen = [number]
        for col, other in known.items():
            if col != pos and bool(allowed[pos, col]):
                seen.append(other)
        center, spread = _scale(seen)
        values[0, pos] = (number - center) / spread
    return torch.tensor(ids).unsqueeze(0), values, missing, allowed.unsqueeze(0)


def _see_past(allowed: Tensor, rows: list[int], past_end: int) -> None:
    if not rows or past_end <= 0:
        return
    allowed[torch.tensor(rows), :past_end] = True


def _see_all(allowed: Tensor, rows: list[int], cols: list[int]) -> None:
    if not rows or not cols:
        return
    allowed[torch.tensor(rows).unsqueeze(1), torch.tensor(cols).unsqueeze(0)] = True


def _see_earlier(allowed: Tensor, rows: list[int], cols: list[int]) -> None:
    if not rows or not cols:
        return
    row = torch.tensor(rows)
    col = torch.tensor(cols)
    allowed[row.unsqueeze(1), col.unsqueeze(0)] = col.unsqueeze(0) <= row.unsqueeze(1)


def block_rows(block: Block, past: list[float]) -> tuple[Tensor, Tensor, Tensor]:
    """One finished block as it would be appended. ``past`` is every number already on the stand."""
    ids = [mark("learn" if block.origin == "learn" else "check")]
    for token in block.sentence:
        ids.append(token_id(token) if token in vocab() else mark("missing"))
    notes = list(block.spans or ())
    numbers: list[float | None] = []
    if notes:
        for note in notes:
            for number in (note.score, note.residual):
                ids.append(mark("quiet"))
                numbers.append(None if number is None else float(number))
    else:
        ids.append(mark("missing"))
        numbers.append(None)
    if block.ask:
        ids.append(mark("ask"))
    elif block.verdict == "kept":
        ids.append(mark("kept"))
    elif block.verdict == "dead":
        ids.append(mark("dead"))
    else:
        ids.append(mark("none"))
    values = torch.zeros(1, len(ids))
    missing = torch.zeros(1, len(ids), dtype=torch.bool)
    cursor = 1 + len(tuple(block.sentence))
    local: list[float] = []
    for number in numbers:
        if number is None:
            missing[0, cursor] = True
        else:
            center, spread = _scale(list(past) + local + [number])
            values[0, cursor] = (number - center) / spread
            local.append(number)
        cursor += 1
    return torch.tensor(ids, dtype=torch.long).view(1, -1), values, missing


def held_numbers(blocks: list[Block]) -> list[float]:
    """The numbers on these blocks, in the order the stand stored them."""
    found: list[float] = []
    for block in blocks:
        for note in block.spans or ():
            for number in (note.score, note.residual):
                if number is not None:
                    found.append(float(number))
    return found


def _scale(numbers: list[float]) -> tuple[float, float]:
    if not numbers:
        return 0.0, 1.0
    ordered = sorted(numbers)
    mid = len(ordered) // 2
    center = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    deviations = sorted(abs(number - center) for number in ordered)
    spread = deviations[len(deviations) // 2]
    return center, spread or 1.0
