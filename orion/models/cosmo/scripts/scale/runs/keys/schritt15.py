"""Same injections. A pair is kept when the float32 keys differ. Cache only."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.scripts.scale.runs.keys.schritt14 import SAMPLE, S13

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt15.txt"
DENSE = 500


def main() -> None:
    net, _wide = S13._net()
    fit = S13.A8._join(190, 195)
    past = S13.A8._join(0, 190)
    rows = []
    dense = {}
    for key in sorted(fit):
        raw = fit[key]
        earlier = past.get(key)
        params = S13.parameters(raw, earlier)
        whole = S13._whole(raw, earlier)
        gaze = np.unique(S13._project(whole, *params).astype(np.float32))
        token = S13._token(key)
        sample = gaze if gaze.size <= SAMPLE else gaze[np.linspace(0, gaze.size - 1, SAMPLE).astype(int)]
        rates = _rates(net, token, sample)
        rows.append((key, int(sample.size), rates))
        if key == "depth_ts_ns" and gaze.size >= DENSE:
            mid = gaze.size // 2
            lo = max(0, mid - DENSE // 2)
            dense = _rates(net, token, gaze[lo : lo + DENSE])
            ulp = float(np.nextafter(np.float32(gaze[mid]), np.float32(np.inf)) - np.float32(gaze[mid]))
            print(f"dense around {float(gaze[mid]):.6g} ulp {ulp:.4g} {dense}", flush=True)
        print(f"{key} n {sample.size} mul0 {rates['mul0']:.3f} mul1 {rates['mul1']:.3f} add {rates['add']:.3f}", flush=True)
    token = S13._token("depth_version")
    gaps = {how: S13._pair(net, how, (token, 10.0), (token, 20.0))["rel"] for how in ("mul0", "mul1", "add")}
    small = {how: S13._pair(net, how, (token, 0.01), (token, 0.02))["rel"] for how in ("mul0", "mul1", "add")}
    lines = _decide(rows, dense, gaps, small)
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _rates(net, token: int, gaze: np.ndarray) -> dict[str, float]:
    if gaze.size < 2:
        return {"mul0": 1.0, "mul1": 1.0, "add": 1.0}
    out = {}
    for how in ("mul0", "mul1", "add"):
        _pre, keys = S13._forward(net, token, gaze.astype(np.float64), how)
        stored = keys.astype(np.float32)
        out[how] = float(np.mean(np.any(stored[1:] != stored[:-1], axis=1)))
    return out


def _decide(rows, dense, gaps, small) -> list[str]:
    lines = ["step 15 float32-key keep-rate"]
    medians = {}
    for how in ("mul0", "mul1", "add"):
        medians[how] = float(np.median([rates[how] for _k, _n, rates in rows]))
        lines.append(f"median {how} {medians[how]:.4f}")
    by_key = {key: rates for key, _n, rates in rows}
    for key in ("depth_ts_ns", "depth_cts_ns", "depth_version", "ticker_hold_vol"):
        rates = by_key[key]
        lines.append(f"{key} mul0 {rates['mul0']:.4f} mul1 {rates['mul1']:.4f} add {rates['add']:.4f}")
    if dense:
        lines.append(
            f"dense500 mul0 {dense['mul0']:.4f} mul1 {dense['mul1']:.4f} add {dense['add']:.4f}"
        )
    for how in ("mul0", "mul1", "add"):
        lines.append(f"10vs20 {how} rel {gaps[how]:.4g}  0.01vs0.02 rel {small[how]:.4g}")
    winner = "mul1" if medians["mul1"] >= medians["add"] else "add"
    if abs(medians["mul1"] - medians["add"]) < 0.01:
        clock = by_key["depth_ts_ns"]
        if abs(clock["mul1"] - clock["add"]) < 0.01:
            winner = "mul1"
        else:
            winner = "mul1" if clock["mul1"] >= clock["add"] else "add"
    lines.append(f"winner {winner}")
    dense_rate = dense.get(winner, 0.0)
    passed = (
        medians[winner] >= 0.95
        and by_key["depth_ts_ns"][winner] >= 0.90
        and dense_rate >= 0.50
        and gaps[winner] >= 1e-3
        and small[winner] >= 1e-3
        and medians["mul0"] < medians[winner]
    )
    lines.append("pass" if passed else "fail")
    return lines


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()
