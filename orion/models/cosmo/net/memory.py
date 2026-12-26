"""Ein getragener Zustand je Symbol. Das Fenster bleibt. Der Zustand läuft mit."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from orion.models.cosmo.config import MEMORY_STEPS, STATE, WIDTH


class Memory(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token = nn.Linear(STATE, WIDTH)
        self.gate = nn.Linear(WIDTH + STATE, STATE)
        self.cand = nn.Linear(WIDTH + STATE, STATE)

    def empty(self, batch: int, device, dtype=torch.float32) -> Tensor:
        return torch.zeros(batch, STATE, device=device, dtype=dtype)

    def ready(self, sight) -> Tensor:
        """The state this sight reads. Missing state starts empty."""
        batch = sight.task.shape[0] if sight.task.dim() == 2 else 1
        device = sight.task.device
        held = getattr(sight, "memory", None)
        if held is None:
            return self.empty(batch, device)
        state = held if held.dim() == 2 else held.unsqueeze(0)
        if state.shape[0] == 1 and batch > 1:
            state = state.expand(batch, -1)
        return state.to(device=device, dtype=torch.float32)

    def write(self, hidden: Tensor, state: Tensor) -> Tensor:
        """Selective gated update. The old state stays unless the stamp opens the gate."""
        held = state
        for _ in range(MEMORY_STEPS):
            joined = torch.cat((hidden.float(), held.float()), dim=-1)
            gate = torch.sigmoid(self.gate(joined))
            cand = torch.tanh(self.cand(joined))
            held = gate * cand + (1.0 - gate) * held
        return held


def dump(state: Tensor | None) -> Tensor | None:
    if state is None:
        return None
    held = state.detach().cpu()
    return held[0] if held.dim() == 2 and held.shape[0] == 1 else held


def load(held, device) -> Tensor | None:
    if held is None:
        return None
    state = held if torch.is_tensor(held) else torch.tensor(held, dtype=torch.float32)
    if state.dim() == 1:
        state = state.unsqueeze(0)
    return state.to(device=device, dtype=torch.float32)


def norm(state: Tensor | None) -> float:
    if state is None:
        return 0.0
    return float(state.detach().float().norm())
