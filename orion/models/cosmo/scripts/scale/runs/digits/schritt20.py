"""Four channels as four keys, one shared look, bias ones. Cache not required for the grid."""

from __future__ import annotations

import sys

import numpy as np
import torch

from orion.models.cosmo.scripts.scale.runs.keys.schritt13 import _net, _token
from orion.models.cosmo.scripts.scale.runs.digits.schritt19 import SERIES, WIDTH, _channels, _levels, _rebuild
from orion.models.cosmo.scripts.scale.runs.digits import schritt17 as S17

S13 = S17.S13
HERE_OUT = S17.HERE / "schritt20.txt"
STEP = 1_000_000 / (WIDTH / 4)
MID_STEP = 1 / 16


def main() -> None:
    net, _wide = _net()
    layer = net.decoder.layers[0]
    weight = net.look.weight.detach()
    ones = torch.ones(net.width)
    tokens = [_token(name) for name in ("depth", "deal", "ticker", "fair")]
    fine = np.arange(-2.0, 2.0, STEP, dtype=np.float64)
    fine = fine[fine + STEP < 2.0]
    mid = np.arange(-2.0, 2.0, MID_STEP, dtype=np.float64)
    mid = mid[mid + MID_STEP <= 2.0]
    fine_rel = _min_rel(net, layer, weight, ones, tokens[0], fine, STEP)
    mid_rel = _min_rel(net, layer, weight, ones, tokens[1], mid, MID_STEP)
    ten = _rel_pair(net, layer, weight, ones, _token("depth_version"), 10.0, 20.0)
    lines = [
        "step 20 separate keys, shared look, bias ones",
        f"fine step {STEP:.6g} grid {fine.size} min rel {fine_rel:.4g}",
        f"mid step {MID_STEP:.6g} grid {mid.size} min rel {mid_rel:.4g}",
        f"10 vs 20 rel {ten:.4g}",
    ]
    lines.extend(_rebuild_cut(net))
    passed = fine_rel >= 1e-3 and mid_rel >= 1e-3 and ten >= 1e-3
    lines.append("pass" if passed else "fail")
    text = "\n".join(lines) + "\n"
    HERE_OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _key(net, layer, weight, ones, token: int, values: np.ndarray) -> np.ndarray:
    ids = torch.full((1, len(values)), token, dtype=torch.long)
    embed = net.embed(ids)
    part = torch.tensor(values, dtype=torch.float32).view(1, -1, 1)
    hidden = embed * torch.nn.functional.linear(part, weight, ones)
    return layer.k(layer.norm1(hidden))[0].detach().numpy()


def _min_rel(net, layer, weight, ones, token: int, grid: np.ndarray, step: float) -> float:
    with torch.no_grad():
        left = _key(net, layer, weight, ones, token, grid)
        right = _key(net, layer, weight, ones, token, grid + step)
    rel = S17._rel(left, right)
    return float(np.min(rel))


def _rel_pair(net, layer, weight, ones, token: int, a: float, b: float) -> float:
    with torch.no_grad():
        keys = _key(net, layer, weight, ones, token, np.array([a, b]))
    return float(S17._rel(keys[:1], keys[1:])[0])


def _rebuild_cut(net) -> list[str]:
    fit = S13.A8._join(190, 195)
    past = S13.A8._join(0, 190)
    lines = []
    for key in SERIES:
        whole = S13._whole(fit[key], past.get(key))
        enc = S17._encoding(fit[key], whole, 8)
        enc["W"] = WIDTH
        index, _folded = S17._fold(whole, enc["center"], enc["W"])
        levels = _levels(index)
        _idx, chan = _channels(whole, enc, levels)
        back = _rebuild(chan.astype(np.float32), enc, levels)
        err = np.max(np.abs(back - whole))
        lines.append(f"rebuild {key} max abs ns {err:.4g} legal {int(S17._legal(whole, back).sum())}/{whole.size}")
    return lines


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()
