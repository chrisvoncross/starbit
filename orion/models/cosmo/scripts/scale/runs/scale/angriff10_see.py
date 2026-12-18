"""Third run of the step 10 attack: does ``net.see`` keep the gaze magnitude?

A fresh ``Net`` with seed 0, as a run starts when ``last.pt`` has no ``look``
weights. Distinct first-layer keys are counted at 6 decimals for distinct gaze
values of one token: a grid from -3 to 3, and the real gaze of
``depth_version`` at the minute cut ending 199.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

from orion.models.cosmo.hound.encode import token_id
from orion.models.cosmo.hound.net import Net
from orion.models.cosmo.hound.scale import _project, _unique, parameters

HERE = Path(__file__).resolve().parent
OUT = HERE / "angriff10_see.txt"
CKPT = Path("/workspace/starbit/orion/runs/hound/ckpt/last.pt")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _keys(net: Net, token: int, values: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        grown = net.see([token] * len(values), [float(v) for v in values], [False] * len(values), list(range(len(values))))
    key = grown[0][0][0]
    return key.permute(1, 0, 2).reshape(len(values), -1).numpy()


def _count(keys: np.ndarray) -> int:
    return int(np.unique(np.round(keys, 6), axis=0).shape[0])


def main() -> None:
    torch.manual_seed(0)
    net = Net()
    token = token_id("depth_version")
    out = [f"fresh Net seed 0, look.bias absmax {float(net.look.bias.abs().max()):.3g}"]
    payload = torch.load(CKPT, map_location="cpu", weights_only=False)
    look_keys = [name for name in payload["model"] if name.startswith("look")]
    out.append(f"last.pt model keys starting with look: {look_keys}")

    grid = np.linspace(-3.0, 3.0, 1000)
    keys = _keys(net, token, grid)
    out.append(f"grid -3..3, 1000 values: distinct first-layer keys {_count(keys)}")
    outer = np.abs(grid) >= 0.05
    out.append(
        f"  among the {int(outer.sum())} values with |v| >= 0.05: distinct keys {_count(keys[outer])}, "
        f"largest key gap {float(np.max(np.abs(keys[outer][grid[outer] > 0] - keys[outer][grid[outer] > 0][0]))):.3g}"
    )
    for v in (0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 3.0, 389.0, 1.8e18):
        a, b = _keys(net, token, np.array([v, 2.0 * v]))
        out.append(f"  v {v:g} vs {2 * v:g}: key max diff {float(np.max(np.abs(a - b))):.3g}")

    a8 = _load("angriff8")
    fit = a8._join(194, 199, {"depth_version"})["depth_version"]
    past = a8._join(0, 194, {"depth_version"})["depth_version"]
    params = parameters(fit, past)
    whole = _unique(np.concatenate([past, fit]))
    pick = whole[np.linspace(0, whole.size - 1, 1000).astype(int)]
    gaze = _project(pick, *params)
    keys = _keys(net, token, gaze)
    out.append(
        f"depth_version t=199 params {params[0]} scale {params[2]:.6g}: 1000 distinct tape values, "
        f"distinct float32 gaze {np.unique(gaze.astype(np.float32)).size}, distinct first-layer keys {_count(keys)}"
    )
    text = "\n".join(out) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()
