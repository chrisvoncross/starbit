"""Ein Checkpoint. Voller Trainingsstand. latest zeigt auf den letzten fertigen Schritt."""

from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from orion.models.cosmo.config import KEEP_LAST

KEEP = Path(__file__).resolve().parent / "keep"


def save(step: int, payload: dict) -> Path:
    """Write step_N atomically, mark .done, then move latest."""
    KEEP.mkdir(parents=True, exist_ok=True)
    folder = KEEP / f"step_{step}"
    tmp = KEEP / f".step_{step}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    torch.save(payload, tmp / "train.pt")
    (tmp / ".done").write_text(str(step), encoding="utf-8")
    if folder.exists():
        shutil.rmtree(folder)
    os.replace(tmp, folder)
    latest = KEEP / "latest"
    pointer = KEEP / ".latest.tmp"
    if pointer.exists() or pointer.is_symlink():
        pointer.unlink()
    pointer.symlink_to(folder.name)
    os.replace(pointer, latest)
    _trim()
    return folder


def load_latest() -> dict | None:
    folder = latest_dir()
    if folder is None:
        return None
    return torch.load(folder / "train.pt", map_location="cpu", weights_only=False)


def latest_dir() -> Path | None:
    latest = KEEP / "latest"
    if latest.is_symlink() or latest.exists():
        folder = latest.resolve()
        if _complete(folder):
            return folder
    if not KEEP.is_dir():
        return None
    found = []
    for path in KEEP.iterdir():
        if path.is_dir() and path.name.startswith("step_") and _complete(path):
            found.append(path)
    if not found:
        return None
    return max(found, key=lambda path: int(path.name.removeprefix("step_")))


def pack(
    step: int,
    net,
    opt,
    kept: dict,
    recv_ms: int,
    epoch: int = 0,
    best: float | None = None,
    wait: int = 0,
    seen: dict[int, int] | None = None,
    lanes: dict | None = None,
) -> dict:
    return {
        "step": step,
        "epoch": epoch,
        "best": best,
        "wait": wait,
        "net": _cpu(net.state_dict()),
        "opt": _cpu(opt.state_dict()),
        "kept": {int(symbol): _kept_dump(held) for symbol, held in kept.items()},
        "seen": {int(symbol): int(count) for symbol, count in (seen or {}).items()},
        "lanes": lanes or {},
        "recv_ms": recv_ms,
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }


def restore(payload: dict, net, opt) -> tuple[int, dict]:
    net.load_state_dict(payload["net"])
    opt.load_state_dict(payload["opt"])
    rng = payload.get("rng") or {}
    if "torch" in rng:
        torch.set_rng_state(rng["torch"])
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    if "numpy" in rng:
        np.random.set_state(rng["numpy"])
    if "python" in rng:
        random.setstate(rng["python"])
    kept = payload.get("kept") or {}
    if not isinstance(kept, dict):
        raise RuntimeError("checkpoint kept is not per symbol")
    return int(payload["step"]), {int(symbol): held for symbol, held in kept.items()}


def _cpu(held):
    """Async save writes CPU tensors. The train thread keeps the live GPU weights."""
    if torch.is_tensor(held):
        return held.detach().cpu()
    if isinstance(held, dict):
        return {key: _cpu(value) for key, value in held.items()}
    if isinstance(held, list):
        return [_cpu(value) for value in held]
    if isinstance(held, tuple):
        return tuple(_cpu(value) for value in held)
    return held


def _kept_dump(held):
    dump = getattr(held, "dump", None)
    if dump is not None:
        return dump()
    if isinstance(held, dict):
        return held
    return {"names": list(held or ())}


def _complete(folder: Path) -> bool:
    return folder.is_dir() and (folder / "train.pt").is_file() and (folder / ".done").is_file()


def _trim() -> None:
    found = sorted(
        (path for path in KEEP.iterdir() if path.is_dir() and path.name.startswith("step_") and _complete(path)),
        key=lambda path: int(path.name.removeprefix("step_")),
    )
    for path in found[:-KEEP_LAST]:
        shutil.rmtree(path)
