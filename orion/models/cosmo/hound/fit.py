"""Ein Durchgang über die Spur. Danach ist der Cache neu. Trainiert wird der Satz, unter der Maske."""

from __future__ import annotations

from pathlib import Path

import torch

from orion.models.cosmo.grammar import DEPTH, allows, opened, vocab
from orion.models.cosmo.hound.encode import sequence
from orion.models.cosmo.hound.net import Net
from orion.models.cosmo.trace.block import Block


def step(net: Net, opt, blocks: list[Block], sharp: float = 1.0, curve=None) -> Net:
    """One update on this piece. The net and the step memory stay the ones passed in."""
    if not blocks:
        return net
    net.fit_vocab()
    net.train()
    ids, values, missing, allowed = sequence(blocks)
    places = _places(blocks)
    weight_of = curve or (lambda residual: 1.0 + abs(residual or 0.0))
    opt.zero_grad()
    grip, number = net(ids, values, missing, allowed)
    loss = _loss(grip[0], number[0], blocks, places, weight_of, sharp)
    loss.backward()
    opt.step()
    return net


def fit(net: Net, blocks: list[Block], steps: int = 1, lr: float = 1e-3, path: Path | None = None, sharp: float = 1.0, curve=None) -> Net:
    """One closed pass. The rate and the weight curve are parameters. Later hours do not choose them."""
    if not blocks:
        return net
    net.fit_vocab()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        step(net, opt, blocks, sharp, curve)
    net.eval()
    net.cache = None
    if path is not None:
        torch.save(net.state_dict(), path)
    return net


def _places(blocks: list[Block]) -> list[tuple[int, int, int]]:
    cursor = 0
    found = []
    names = vocab()
    for block_index, block in enumerate(blocks):
        cursor += 1
        for token_index, token in enumerate(block.sentence):
            target = names.index(token) if token in names else None
            found.append((block_index, cursor, token_index if target is not None else -1))
            cursor += 1
        cursor += 2 * len(block.spans) if block.spans else 1
        cursor += 1
    return found


def _loss(grip, number, blocks: list[Block], places, curve, sharp: float):
    names = vocab()
    rows = []
    targets = []
    weights = []
    numbers = []
    truths = []
    by_block: dict[int, list[int]] = {}
    for block_index, block in enumerate(blocks):
        by_block[block_index] = []
        legal = _legal(block.sentence, names)
        for token_index, token in enumerate(block.sentence):
            if token not in names:
                continue
            by_block[block_index].append(token_index)
    used = [item for item in places if item[2] >= 0]
    if not used:
        return grip.sum() * 0.0
    for block_index, pos, token_index in used:
        block = blocks[block_index]
        legal = _legal(block.sentence, names)[token_index]
        logits = grip[pos - 1].masked_fill(~legal, float("-inf"))
        rows.append(logits)
        targets.append(names.index(block.sentence[token_index]))
        rest = _rest(block)
        weights.append(curve(rest))
        if token_index == len(block.sentence) - 1:
            score = next((note.score for note in block.spans if note.score is not None), None)
            numbers.append(number[pos])
            truths.append([0.0 if score is None else score, 0.0 if rest is None else rest])
    pred = torch.stack(rows)
    target = torch.tensor(targets)
    scale = torch.tensor(weights, dtype=pred.dtype)
    ce = torch.nn.functional.cross_entropy(pred, target, reduction="none")
    step = (ce * scale).mean()
    if numbers:
        got = torch.stack(numbers)
        truth = torch.tensor(truths, dtype=got.dtype)
        err = (got - truth).abs().mean(dim=-1)
        gate = torch.exp(-(err.detach() ** 2) / (2.0 * sharp * sharp))
        step = step + (gate * err).mean()
    return step


def _rest(block: Block) -> float | None:
    found = [note.residual for note in block.spans if note.residual is not None]
    if not found:
        return None
    return max(found, key=abs)


def _legal(sentence: tuple[str, ...], names: tuple[str, ...]) -> list[torch.Tensor]:
    slots = (f"expr{DEPTH}",)
    rows = []
    for token in sentence:
        place = slots[0]
        rows.append(torch.tensor([allows(place, name) for name in names], dtype=torch.bool))
        slots = opened(place, token) + slots[1:]
    return rows
