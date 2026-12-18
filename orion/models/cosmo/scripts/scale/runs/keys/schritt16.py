"""Median relative key gap. No binary keep-rate. Cache only."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.scripts.scale.runs.keys.schritt14 import S13
from orion.models.cosmo.scripts.scale.runs.keys.schritt15 import DENSE

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt16.txt"
SAMPLE = 2_000


def main() -> None:
    net, _wide = S13._net()
    fit = S13.A8._join(190, 195)
    past = S13.A8._join(0, 190)
    lines = ["step 16 median relative adjacent key gap"]
    for key in ("depth_ts_ns", "deal", "ticker_high_24"):
        raw = fit[key]
        earlier = past.get(key)
        params = S13.parameters(raw, earlier)
        gaze = np.unique(S13._project(S13._whole(raw, earlier), *params).astype(np.float32))
        sample = gaze if gaze.size <= SAMPLE else gaze[np.linspace(0, gaze.size - 1, SAMPLE).astype(int)]
        token = S13._token(key)
        lines.append(f"{key} sample {sample.size} " + _fmt(_gaps(net, token, sample)))
        if key == "depth_ts_ns" and gaze.size >= DENSE:
            mid = gaze.size // 2
            lo = max(0, mid - DENSE // 2)
            chunk = gaze[lo : lo + DENSE]
            ulp = float(np.nextafter(np.float32(gaze[mid]), np.float32(np.inf)) - np.float32(gaze[mid]))
            lines.append(
                f"dense around {float(gaze[mid]):.6g} ulp {ulp:.4g} n {chunk.size} " + _fmt(_gaps(net, token, chunk))
            )
    token = S13._token("depth_version")
    for how in ("mul0", "mul1", "add"):
        rel = S13._pair(net, how, (token, 10.0), (token, 20.0))["rel"]
        lines.append(f"10vs20 {how} rel {rel:.4g}")
    text = "\n".join(lines) + "\n" + _verdict(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _gaps(net, token: int, gaze: np.ndarray) -> dict[str, float]:
    out = {}
    for how in ("mul0", "mul1", "add"):
        _pre, keys = S13._forward(net, token, gaze.astype(np.float64), how)
        scale = np.linalg.norm(keys, axis=1)
        scale = 0.5 * (scale[:-1] + scale[1:])
        gap = np.linalg.norm(np.diff(keys, axis=0), axis=1)
        rel = np.divide(gap, scale, out=np.zeros_like(gap), where=scale > 0)
        out[how] = float(np.median(rel))
    return out


def _fmt(gaps: dict[str, float]) -> str:
    return " ".join(f"{name} {value:.4g}" for name, value in gaps.items())


def _verdict(lines: list[str]) -> str:
    dense = next(line for line in lines if line.startswith("dense"))
    parts = dict(zip(dense.split()[-6::2], dense.split()[-5::2]))
    # parsed loosely below from the stored floats in the line
    vals = {}
    tokens = dense.split()
    for name in ("mul0", "mul1", "add"):
        vals[name] = float(tokens[tokens.index(name) + 1])
    winner = "mul1" if vals["mul1"] >= vals["add"] else "add"
    ten = next(float(line.split()[-1]) for line in lines if line.startswith(f"10vs20 {winner}"))
    ok = vals[winner] >= 10 * vals["mul0"] and vals[winner] >= 1e-4 and ten >= 1e-3
    return f"winner {winner} dense {vals[winner]:.4g} mul0 {vals['mul0']:.4g} 10vs20 {ten:.4g} " + ("pass" if ok else "fail")


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()
