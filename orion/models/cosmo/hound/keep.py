"""The resume file. Weights, the step memory, the reference, and the draw state.

A step writes ``last.pt`` and one numbered file. The numbered files stay at
three. A crash during the write leaves the previous file in place. A best file
is a later choice on a held-out number. This window does not write one, and the
place in the tape is not in the file.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import torch

from orion.models.cosmo.hound.fit import Anchor
from orion.models.cosmo.hound.net import Net

KEEP = Path(__file__).resolve().parents[3] / "runs" / "hound" / "ckpt"
_RING = 3


def save(folder: Path, net: Net, opt, anchor: Anchor, steps: int, hits: int, quiet: int) -> None:
    """Write the resume state. The caller passes the folder."""
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    payload = _payload(net, opt, anchor, steps, hits, quiet)
    _write(root / "last.pt", payload)
    _write(root / f"step_{steps:06d}.pt", payload)
    _prune(root)


def load(folder: Path, net: Net, opt, anchor: Anchor) -> dict | None:
    """Load ``last.pt`` into the live net. Missing file means a fresh start."""
    path = Path(folder) / "last.pt"
    if not path.is_file():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(payload["model"])
    opt.load_state_dict(payload["optimizer"])
    device = next(net.parameters()).device
    for state in opt.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)
    anchor.net.load_state_dict(payload["reference"])
    anchor.updates = int(payload["updates"])
    random.setstate(payload["python"])
    torch.set_rng_state(payload["torch"])
    if "cuda" in payload and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["cuda"])
    return {"steps": int(payload["steps"]), "hits": int(payload["hits"]), "quiet": int(payload["quiet"])}


def _payload(net: Net, opt, anchor: Anchor, steps: int, hits: int, quiet: int) -> dict:
    payload = {
        "model": _cpu(net.state_dict()),
        "optimizer": _cpu(opt.state_dict()),
        "reference": _cpu(anchor.net.state_dict()),
        "updates": anchor.updates,
        "steps": steps,
        "hits": hits,
        "quiet": quiet,
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda"] = torch.cuda.get_rng_state_all()
    return payload


def _write(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _prune(root: Path) -> None:
    named = sorted(root.glob("step_*.pt"))
    for old in named[:-_RING]:
        old.unlink()


def _cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu(item) for item in value)
    return value
