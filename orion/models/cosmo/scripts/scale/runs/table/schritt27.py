"""Flat levels under the installed map. Cache only, nothing installed.

A series is flat on a cut when its fit is flat. The map is ``parameters(fit, past)``,
which for a flat fit is ``_flat(fit)``. It is laid on every distinct value seen so far.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from orion.models.cosmo.hound.clock import PRICE, SERIES
from orion.models.cosmo.hound.scale import _kind, _unique, apply, parameters

HERE_OUT = Path(__file__).resolve().parent / "schritt27.txt"
CUTS = (30, 100, 195, 199)
LOOK = 5


def main() -> None:
    from orion.models.cosmo.scripts.scale.runs.scale.angriff8 import _join
    from orion.models.cosmo.scripts.scale.runs.keys.schritt13 import _net

    net, _wide = _net()
    lines = ["step 27 flat levels, installed map, net seed 0, bias ones"]
    lines.append("series\tcut\tparams\tlevels\tmerges32\tall_one\tmin_abs_gaze\tmax_abs_gaze\tloud_vs_0\tneighbor_ulps\tneighbor_key")
    failed = []
    for end in CUTS:
        fit = _join(end - LOOK, end)
        flat = sorted(key for key, values in fit.items() if key not in SERIES and key not in PRICE and _kind(values) == "flat")
        past = _join(0, end - LOOK, flat)
        for key in flat:
            row, ok = _row(net, key, end, fit[key], past.get(key, np.empty(0)))
            lines.append(row)
            if not ok:
                failed.append(f"{key}@{end}")
    lines.append("")
    lines.extend(_pairs(net))
    lines.append("")
    lines.append(f"failed rows: {len(failed)} {' '.join(failed)}")
    text = "\n".join(lines) + "\n"
    HERE_OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _row(net, key: str, end: int, fit: np.ndarray, past: np.ndarray) -> tuple[str, bool]:
    from orion.models.cosmo.scripts.scale.runs.keys.schritt13 import _token

    params = parameters(fit, past if past.size else None)
    band = _unique(np.concatenate([past, fit]) if past.size else fit)
    gaze = np.array([apply(float(x), params) for x in band], dtype=np.float64)
    stored = gaze.astype(np.float32)
    merges = int(np.sum(np.diff(stored) == 0)) if band.size > 1 else 0
    all_one = bool(np.all(np.abs(stored - 1.0) < 1e-6))
    nonzero = np.abs(gaze[np.abs(gaze) > 0])
    lo = float(nonzero.min()) if nonzero.size else 0.0
    hi = float(nonzero.max()) if nonzero.size else 0.0
    token = _token(key)
    keys = _keys(net, token, np.concatenate([[0.0], stored.astype(np.float64)]))
    loud = _rel(keys[1:], np.repeat(keys[:1], band.size, axis=0))
    ulps = "-"
    neighbor = "-"
    if band.size > 1:
        steps = np.diff(stored.astype(np.float64)) / np.spacing(np.abs(stored[1:]))
        ulps = f"{float(steps.min()):.3g}"
        neighbor = f"{float(np.min(_rel(keys[1:-1], keys[2:]))):.3g}"
    ok = merges == 0 and not all_one
    params_text = f"{params[0]},{params[1]:g},{params[2]:g},{params[3]:g}"
    return (
        f"{key}\t{end}\t{params_text}\t{band.size}\t{merges}\t{int(all_one)}\t{lo:.4g}\t{hi:.4g}\t"
        f"{float(loud.min()):.3g}..{float(loud.max()):.3g}\t{ulps}\t{neighbor}",
        ok,
    )


def _pairs(net) -> list[str]:
    from orion.models.cosmo.hound.scale import _flat
    from orion.models.cosmo.scripts.scale.runs.keys.schritt13 import _token

    out = []
    version = _token("depth_version")
    flat = _token("funding_max_rate")
    raw = _keys(net, version, np.array([10.0, 20.0]))
    out.append(f"gaze 10 vs 20, token depth_version: rel {float(_rel(raw[:1], raw[1:])[0]):.4g}")
    lone = [apply(10.0, _flat(np.array([10.0]))), apply(20.0, _flat(np.array([20.0])))]
    keys = _keys(net, flat, np.array(lone))
    out.append(f"lone 10 vs lone 20 through _flat: gaze {lone[0]:.6g} vs {lone[1]:.6g}, token funding_max_rate: rel {float(_rel(keys[:1], keys[1:])[0]):.4g}")
    levels = np.array([0.0, 0.003, -0.003, 1.0, 1.8184, 11.43, 11.53, 28.91])
    keys = _keys(net, flat, levels)
    loud = _rel(keys[1:], np.repeat(keys[:1], levels.size - 1, axis=0))
    out.append("loudness, rel key distance to gaze 0, token funding_max_rate: " + "  ".join(f"{v:g}:{d:.3g}" for v, d in zip(levels[1:], loud)))
    return out


def _keys(net, token: int, values: np.ndarray) -> np.ndarray:
    layer = net.decoder.layers[0]
    with torch.no_grad():
        ids = torch.full((1, len(values)), token, dtype=torch.long)
        embed = net.embed(ids)
        part = torch.tensor(np.asarray(values, dtype=np.float32)).view(1, -1, 1)
        hidden = embed * torch.nn.functional.linear(part, net.look.weight, torch.ones(net.width))
        return layer.k(layer.norm1(hidden))[0].numpy()


def _rel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    gap = np.linalg.norm(a.astype(np.float64) - b.astype(np.float64), axis=-1)
    scale = 0.5 * (np.linalg.norm(a.astype(np.float64), axis=-1) + np.linalg.norm(b.astype(np.float64), axis=-1))
    return np.divide(gap, scale, out=np.zeros_like(gap), where=scale > 0)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()
