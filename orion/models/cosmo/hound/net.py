"""Der Sucher als Modul. Breite, Tiefe und Lernrate bleiben Parameter."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from orion.models.cosmo.grammar import vocab
from orion.models.cosmo.hound.decoder import Decoder
from orion.models.cosmo.hound.encode import block_rows, held_numbers, mark, sequence, size, token_id
from orion.models.cosmo.hound.pool import Pool
from orion.models.cosmo.trace.block import Block


class Net(nn.Module):
    """Causal searcher. The width is a start, not a measured optimum."""

    def __init__(self, width: int = 32, layers: int = 2, heads: int = 4) -> None:
        super().__init__()
        self.width = width
        self.embed = nn.Embedding(size(), width)
        self.value = nn.Parameter(torch.zeros(width))
        self.look = nn.Linear(1, width)
        nn.init.normal_(self.look.weight, std=1.0)
        nn.init.ones_(self.look.bias)
        self.decoder = Decoder(width, layers, heads)
        self.grip = nn.Linear(width, len(vocab()))
        self.number = nn.Linear(width, 2)
        self.pool = Pool(width, heads)
        self.use_pool = False

    def forward(self, token_ids: Tensor, values: Tensor, missing: Tensor, allowed: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.embed(token_ids) + values.unsqueeze(-1) * self.value
        hidden = torch.where(missing.unsqueeze(-1), self.embed.weight[mark("missing")], hidden)
        hidden = self.decoder(hidden, allowed)
        return self.grip(hidden), self.number(hidden)

    def logits(self, blocks: list[Block], prefix: tuple[str, ...] = ()) -> Tensor:
        self.fit_vocab()
        ids, values, missing, allowed = sequence(blocks, prefix, origin="check")
        grip, _number = self.forward(ids, values, missing, allowed)
        return grip[0, -1]

    def remember(self, blocks: list[Block], stand: list[tuple[Tensor, Tensor]] | None = None) -> list[tuple[Tensor, Tensor]]:
        """Keys and values of the finished blocks. A stand already there stays in front."""
        self.fit_vocab()
        if not blocks:
            return self._blank() if stand is None else stand
        ids, values, missing, allowed = sequence(blocks)
        if stand is not None and stand[0][0].shape[2] > 0:
            past = stand[0][0].shape[2]
            length = ids.shape[1]
            wide = torch.zeros(1, length, past + length, dtype=torch.bool)
            wide[:, :, :past] = True
            wide[:, :, past:] = allowed
            allowed = wide
        else:
            stand = None
        return self._fold(ids, values, missing, allowed, stand)

    def see(self, ids: list[int], values: list[float], missing: list[bool], buckets: list[int]) -> list[tuple[Tensor, Tensor]]:
        """Every print up to the line stays its own key. The sentence reads them. A print reads no other print."""
        self.fit_vocab()
        if not ids:
            return self._blank()
        idt = torch.tensor(ids, dtype=torch.long).view(1, -1)
        valt = torch.tensor(values, dtype=torch.float32).view(1, -1, 1)
        mis = torch.tensor(missing, dtype=torch.bool).view(1, -1)
        hidden = self.embed(idt) * self.look(valt)
        hidden = torch.where(mis.unsqueeze(-1), self.embed.weight[mark("missing")], hidden)
        return self._each(hidden)

    def _each(self, hidden: Tensor) -> list[tuple[Tensor, Tensor]]:
        grown = []
        for layer in self.decoder.layers:
            normed = layer.norm1(hidden)
            batch, length, width = normed.shape
            head = width // layer.heads

            def split(tensor: Tensor) -> Tensor:
                return tensor.view(batch, length, layer.heads, head).transpose(1, 2)

            key, value = split(layer.k(normed)), split(layer.v(normed))
            mixed = value.transpose(1, 2).contiguous().view(batch, length, width)
            hidden = hidden + layer.out(mixed)
            fed = layer.norm2(hidden)
            hidden = hidden + layer.down(torch.nn.functional.gelu(layer.up(fed)))
            grown.append((key, value))
        return grown

    def push_many(self, stands: list[list[tuple[Tensor, Tensor]]], token_ids: list[int]) -> tuple[list[list[tuple[Tensor, Tensor]]], list[Tensor]]:
        """One new token on every stand. The logits are the next token, and they match ``logits``."""
        self.fit_vocab()
        batch = len(stands)
        ids = torch.tensor(token_ids, dtype=torch.long).view(batch, 1)
        values = torch.zeros(batch, 1)
        missing = torch.zeros(batch, 1, dtype=torch.bool)
        hidden = self._hidden(ids, values, missing)
        lengths = [stands[index][0][0].shape[2] for index in range(batch)]
        longest = max(lengths) if lengths else 0
        grown: list[list[tuple[Tensor, Tensor]]] = [[] for _ in range(batch)]
        for layer_index, layer in enumerate(self.decoder.layers):
            if longest == 0:
                allowed = torch.ones(batch, 1, 1, dtype=torch.bool)
                hidden, key, value = layer.fold(hidden, allowed)
                for index in range(batch):
                    grown[index].append((key[index : index + 1], value[index : index + 1]))
                continue
            past_key = []
            past_value = []
            for index in range(batch):
                key, value = stands[index][layer_index]
                pad = longest - key.shape[2]
                if pad:
                    key = torch.nn.functional.pad(key, (0, 0, pad, 0))
                    value = torch.nn.functional.pad(value, (0, 0, pad, 0))
                past_key.append(key)
                past_value.append(value)
            allowed = torch.zeros(batch, 1, longest + 1, dtype=torch.bool)
            for index, length in enumerate(lengths):
                allowed[index, 0, longest - length :] = True
            hidden, key, value = layer.more(hidden, allowed, torch.cat(past_key, dim=0), torch.cat(past_value, dim=0))
            for index in range(batch):
                old_key, old_value = stands[index][layer_index]
                grown[index].append((torch.cat((old_key, key[index : index + 1]), dim=2), torch.cat((old_value, value[index : index + 1]), dim=2)))
        grip = self.grip(hidden)
        return grown, [grip[index, -1] for index in range(batch)]

    def ahead(self, stand: list[tuple[Tensor, Tensor]], tokens: tuple[str, ...]) -> Tensor:
        """One forward over a sentence already spoken. Row i names ``tokens[i]``."""
        self.fit_vocab()
        if not tokens:
            return self.grip.weight.new_zeros((0, self.grip.out_features))
        ids = [mark("check")]
        for token in tokens[:-1]:
            ids.append(token_id(token))
        length = len(ids)
        past = stand[0][0].shape[2]
        columns = torch.arange(past + length)
        rows = torch.arange(length)
        allowed = (columns.unsqueeze(0) <= (past + rows).unsqueeze(1)).view(1, length, past + length)
        hidden = self._hidden(torch.tensor(ids, dtype=torch.long).view(1, -1), torch.zeros(1, length), torch.zeros(1, length, dtype=torch.bool))
        if past == 0:
            for layer in self.decoder.layers:
                hidden, _key, _value = layer.fold(hidden, allowed)
        else:
            for layer, (key_past, value_past) in zip(self.decoder.layers, stand):
                hidden, _key, _value = layer.more(hidden, allowed, key_past, value_past)
        return self.grip(hidden)[0]

    def close(self, stand: list[tuple[Tensor, Tensor]], blocks: list[Block], block: Block) -> list[tuple[Tensor, Tensor]]:
        """Append one block. The stand already holds ``blocks`` and is not rebuilt."""
        self.fit_vocab()
        ids, values, missing = block_rows(block, held_numbers(blocks))
        past = stand[0][0].shape[2]
        length = ids.shape[1]
        columns = torch.arange(past + length)
        rows = torch.arange(length)
        allowed = (columns.unsqueeze(0) <= (past + rows).unsqueeze(1)).view(1, length, past + length)
        return self._fold(ids, values, missing, allowed, stand)

    def _hidden(self, ids: Tensor, values: Tensor, missing: Tensor) -> Tensor:
        hidden = self.embed(ids) + values.unsqueeze(-1) * self.value
        return torch.where(missing.unsqueeze(-1), self.embed.weight[mark("missing")], hidden)

    def _fold(self, ids: Tensor, values: Tensor, missing: Tensor, allowed: Tensor, stand: list[tuple[Tensor, Tensor]] | None = None) -> list[tuple[Tensor, Tensor]]:
        return self._fold_hidden(self._hidden(ids, values, missing), allowed, stand)

    def _fold_hidden(self, hidden: Tensor, allowed: Tensor, stand: list[tuple[Tensor, Tensor]] | None = None) -> list[tuple[Tensor, Tensor]]:
        if stand is None or stand[0][0].shape[2] == 0:
            grown = []
            for layer in self.decoder.layers:
                hidden, key, value = layer.fold(hidden, allowed)
                grown.append((key, value))
            return grown
        grown = []
        for layer, (key_past, value_past) in zip(self.decoder.layers, stand):
            hidden, key, value = layer.more(hidden, allowed, key_past, value_past)
            grown.append((torch.cat((key_past, key), dim=2), torch.cat((value_past, value), dim=2)))
        return grown

    def _blank(self) -> list[tuple[Tensor, Tensor]]:
        heads = self.decoder.layers[0].heads
        head = self.width // heads
        return [(torch.empty(1, heads, 0, head), torch.empty(1, heads, 0, head)) for _ in self.decoder.layers]

    def fit_vocab(self) -> None:
        need = len(vocab())
        have = self.grip.out_features
        if need <= have:
            return
        extra = need - have
        embed = nn.Embedding(self.embed.num_embeddings + extra, self.width)
        grown = nn.Linear(self.width, have + extra)
        with torch.no_grad():
            embed.weight[:-extra] = self.embed.weight
            grown.weight[:-extra] = self.grip.weight
            grown.bias[:-extra] = self.grip.bias
        self.embed = embed
        self.grip = grown
