"""Die Gruppe. Mehrere Züge, eine feste Note, eine Referenz, ein Clip und eine KL."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch

from orion.models.cosmo.grammar import vocab
from orion.models.cosmo.hound.net import Net
from orion.models.cosmo.hound.pick import price_mask, sentence_slots
from orion.models.cosmo.trace.block import Block

# DeepSeek-R1, arXiv 2501.12948. Clip 10, KL coefficient 0.001, reference replaced every 400 updates.
_CLIP = 10.0
_KL = 0.001
_REFRESH = 400


@dataclass
class Anchor:
    net: Net
    updates: int = 0


def reference(net: Net) -> Net:
    """A frozen copy. It does not receive the update."""
    twin = copy.deepcopy(net)
    twin.eval()
    for parameter in twin.parameters():
        parameter.requires_grad_(False)
    return twin


def steer(net: Net, opt, anchor: Anchor, context: list[Block], draws: list[tuple[tuple[tuple[str, ...], ...], float]]) -> bool:
    """One update. The spoken sentence is not a label. The direction is the clipped distance from the group, minus the KL to the reference."""
    if len(draws) < 2:
        return False
    rewards = [reward for _sentences, reward in draws]
    center = sum(rewards) / len(rewards)
    spread = (sum((reward - center) ** 2 for reward in rewards) / len(rewards)) ** 0.5
    advantages = [0.0 if spread == 0.0 else (reward - center) / spread for reward in rewards]
    if all(item == 0.0 for item in advantages) and all(torch.equal(live, frozen) for live, frozen in zip(net.parameters(), anchor.net.parameters())):
        return False
    net.fit_vocab()
    anchor.net.fit_vocab()
    net.train()
    opt.zero_grad()
    policy = None
    divergence = None
    used = 0
    for (sentences, _reward), advantage in zip(draws, advantages):
        new = _tokens(net, context, sentences, grad=True)
        if new is None:
            continue
        old = _tokens(net, context, sentences, grad=False)
        frozen = _tokens(anchor.net, context, sentences, grad=False)
        if old is None or frozen is None or old.shape != new.shape or frozen.shape != new.shape:
            continue
        ratio = torch.exp(new.sum() - old.sum())
        term = _policy(ratio, torch.tensor(advantage, dtype=new.dtype))
        policy = term if policy is None else policy + term
        divergence = _kl(new, frozen) if divergence is None else divergence + _kl(new, frozen)
        used += 1
    if policy is None or divergence is None or used == 0:
        return False
    loss = -(policy / used) + _KL * (divergence / used)
    loss.backward()
    opt.step()
    anchor.updates += 1
    if anchor.updates >= _REFRESH:
        anchor.net.load_state_dict(net.state_dict())
        anchor.updates = 0
    return True


def _policy(ratio: torch.Tensor, advantage: torch.Tensor) -> torch.Tensor:
    clipped = ratio.clamp(1.0 - _CLIP, 1.0 + _CLIP)
    return torch.minimum(ratio * advantage, clipped * advantage)


def _kl(new: torch.Tensor, frozen: torch.Tensor) -> torch.Tensor:
    """Schulman's estimator, per token, then the mean. ``frozen`` carries no gradient."""
    gap = frozen.detach() - new
    return (torch.exp(gap) - gap - 1.0).mean()


def link(tokens: tuple[str, ...]) -> Block:
    """One sentence already spoken. It carries no grade yet."""
    return Block((), "learn", None, (), tokens, (), None, False, None, None, None, None)


def _pair(sentence) -> tuple[tuple[str, ...], bool]:
    if len(sentence) == 2 and isinstance(sentence[0], tuple) and isinstance(sentence[1], bool):
        return sentence
    return sentence, True


def _tokens(net: Net, context: list[Block], sentences, grad: bool):
    names = vocab()
    pieces = []
    spoken = list(context)
    grad_on = torch.enable_grad() if grad else torch.no_grad()
    with grad_on:
        for sentence in sentences:
            tokens, as_price = _pair(sentence)
            slots = sentence_slots(tokens, as_price)
            if slots is None:
                return None
            prefix: tuple[str, ...] = ()
            for token, (place, need) in zip(tokens, slots):
                raw = net.logits(spoken, prefix)
                legal = torch.tensor(price_mask(place, need, raw.shape[0]), dtype=torch.bool)
                index = names.index(token)
                if not bool(legal[index]):
                    return None
                masked = raw.masked_fill(~legal, float("-inf"))
                pieces.append(torch.log_softmax(masked, dim=-1)[index])
                prefix = prefix + (token,)
            spoken.append(link(tokens))
    if not pieces:
        return None
    return torch.stack(pieces)
