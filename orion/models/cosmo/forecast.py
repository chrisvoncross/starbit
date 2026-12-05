"""Das kleine Netz. Es nimmt die Zahl aus der Ausführung und nennt den Preis der nächsten Wende."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

LEVELS = (0.1, 0.5, 0.9)


class Forecast(nn.Module):
    """Small causal net. The width is a start, not a measured optimum."""

    def __init__(self, width: int = 16, blocks: int = 2, heads: int = 4) -> None:
        super().__init__()
        if width < 2 or width % 2 or blocks < 1 or heads < 1 or width % heads:
            raise ValueError("width, blocks, and heads must fit")
        self.width = width
        self.lift = nn.Linear(1, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=blocks, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, len(LEVELS))

    def forward(self, values: Tensor) -> Tensor:
        """Quantiles at each moment. The last moment is the price at t.

        ``values`` has shape ``(batch, time)`` and holds one executed number
        per moment, in time order. The result has shape ``(batch, time, 3)``
        for the levels 0.1, 0.5, and 0.9. A later moment does not change an
        earlier price.
        """
        if values.ndim != 2 or values.shape[1] < 1:
            raise ValueError("values are a batch of moments")
        hidden = self.lift(values.unsqueeze(-1))
        hidden = hidden + _places(hidden)
        mask = nn.Transformer.generate_square_subsequent_mask(
            hidden.shape[1], device=hidden.device, dtype=hidden.dtype
        )
        hidden = self.encoder(hidden, mask=mask, is_causal=True)
        raw = self.head(self.norm(hidden))
        low = raw[..., 0]
        mid = low + torch.nn.functional.softplus(raw[..., 1])
        high = mid + torch.nn.functional.softplus(raw[..., 2])
        return torch.stack((low, mid, high), dim=-1)


def _places(hidden: Tensor) -> Tensor:
    length, width = hidden.shape[1], hidden.shape[2]
    position = torch.arange(length, device=hidden.device, dtype=hidden.dtype).unsqueeze(1)
    step = torch.exp(torch.arange(0, width, 2, device=hidden.device, dtype=hidden.dtype) * (-math.log(10000.0) / width))
    angles = position * step
    places = torch.zeros(length, width, device=hidden.device, dtype=hidden.dtype)
    places[:, 0::2] = torch.sin(angles)
    places[:, 1::2] = torch.cos(angles)
    return places


def pinball(pred, target):
    """Pinball of the three levels. The rate that fits them is a start."""
    levels = pred.new_tensor(LEVELS)
    diff = target.unsqueeze(-1) - pred
    return torch.maximum(levels * diff, (levels - 1) * diff).mean()


def fit_soldier(model: Forecast, series: list[Tensor], target: list[float], steps: int = 40, lr: float = 1e-3) -> Forecast:
    """Fit the soldier on learn-hour pictures. The step count is not a measurement."""
    if not series:
        raise ValueError("the soldier is fitted on the learn hours")
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ys = torch.tensor(target, dtype=torch.float32)
    for _ in range(steps):
        opt.zero_grad()
        losses = [pinball(model(values.view(1, -1))[0, -1].view(1, -1), y.view(1)) for values, y in zip(series, ys)]
        torch.stack(losses).mean().backward()
        opt.step()
    model.eval()
    return model
