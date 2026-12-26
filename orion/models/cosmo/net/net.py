"""Kausaler Transformer auf der GPU. Liest die gepackte Sicht und den getragenen Zustand."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from orion.models.cosmo.config import AMP, AMP_DTYPE, EVENT, HEADS, LAYERS, WIDTH
from orion.models.cosmo.net.memory import Memory
from orion.models.cosmo.read.grammar import STREAMS, vocab
from orion.models.cosmo.sight.look import STREAM_ID, Sight, wait


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        names = vocab()
        self.names = names
        self.token = nn.Embedding(max(len(names) + 9, 256), WIDTH)
        self.stream = nn.Embedding(len(STREAM_ID) + 1, WIDTH)
        self.event = nn.Linear(EVENT, WIDTH)
        self.kept = nn.Linear(1, WIDTH)
        self.context = nn.Linear(1, WIDTH)
        self.memory = Memory()
        layer = nn.TransformerEncoderLayer(
            d_model=WIDTH,
            nhead=HEADS,
            dim_feedforward=WIDTH * 4,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=LAYERS)
        self.norm = nn.LayerNorm(WIDTH)
        self.logits = nn.Linear(WIDTH, len(names))
        self.act = nn.Linear(WIDTH, 3)
        self.price = nn.Linear(WIDTH, 2)
        self.next_stream = nn.Linear(WIDTH, len(STREAMS))
        self.next_event = nn.Linear(WIDTH, EVENT)

    def forward(self, sight: Sight, prefix: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        last = self._last(sight, prefix)
        return self.logits(last), self.act(last), self.price(last)

    def ahead(self, sight: Sight) -> tuple[Tensor, Tensor]:
        """Next stream id and next event features from the closed sight."""
        last = self._last(sight, None)
        return self.next_stream(last), self.next_event(last)

    def carry(self, sight: Sight) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Read the sight with the carried state, then write the next state."""
        hidden, state = self.encode(sight, None)
        last = hidden[:, -1]
        return self.logits(last), self.act(last), self.price(last), self.memory.write(last, state)

    def encode(self, sight: Sight, prefix: Tensor | None = None) -> tuple[Tensor, Tensor]:
        wait(sight)
        task = _batch(sight.task)
        stream = _batch(sight.stream)
        event = sight.event if sight.event.dim() == 3 else sight.event.unsqueeze(0)
        kept_id = _batch(sight.kept_id)
        kept_val = _batch(sight.kept_val)
        context = sight.context if sight.context.dim() == 2 else sight.context.unsqueeze(0)
        state = self.memory.ready(sight)
        pieces = []
        pads = []
        batch = task.shape[0]
        if task.shape[-1]:
            pieces.append(self.token(task))
            pads.append(torch.zeros(batch, task.shape[-1], dtype=torch.bool, device=task.device))
        pieces.append(self.memory.token(state).unsqueeze(1))
        pads.append(torch.zeros(batch, 1, dtype=torch.bool, device=task.device))
        if stream.shape[-1]:
            pieces.append(self.stream(stream) + self.event(event))
            pads.append(sight.pad if sight.pad.dim() == 2 else sight.pad.unsqueeze(0))
        if context.shape[-1]:
            pieces.append(self.context(context.unsqueeze(-1)))
            pads.append(torch.zeros(batch, context.shape[-1], dtype=torch.bool, device=context.device))
        if kept_id.shape[-1]:
            pieces.append(self.token(kept_id) + self.kept(kept_val.unsqueeze(-1)))
            pads.append(kept_id == 0)
        if prefix is not None and prefix.numel():
            pref = prefix if prefix.dim() == 2 else prefix.unsqueeze(0)
            pieces.append(self.token(pref))
            pads.append(torch.zeros(pref.shape[0], pref.shape[-1], dtype=torch.bool, device=pref.device))
        tokens = torch.cat(pieces, dim=1)
        pad = torch.cat(pads, dim=1)
        length = tokens.shape[1]
        causal = torch.triu(torch.ones(length, length, device=tokens.device, dtype=torch.bool), diagonal=1)
        hidden = self.encoder(tokens, mask=causal, src_key_padding_mask=pad)
        return self.norm(hidden), state

    def _last(self, sight: Sight, prefix: Tensor | None) -> Tensor:
        hidden, _state = self.encode(sight, prefix)
        return hidden[:, -1]


def mixed():
    """The one autocast. Ampere reads bfloat16."""
    dtype = torch.bfloat16 if AMP_DTYPE == "bfloat16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=AMP)


def count_params(net: Net | None = None) -> int:
    model = Net() if net is None else net
    return sum(parameter.numel() for parameter in model.parameters())


def best_legal(logits: Tensor, legal: Tensor) -> Tensor:
    """The best legal index. No draw. Stays on the device."""
    masked = logits.masked_fill(~legal, float("-inf"))
    return masked.argmax(dim=-1)


def _batch(tensor: Tensor) -> Tensor:
    return tensor.unsqueeze(0) if tensor.dim() == 1 else tensor
