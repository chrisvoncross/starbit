"""Pick one injection on every series. Cache only. Nothing installed here."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt14.txt"
SAMPLE = 2_000
APART = 1e-4


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S13 = _load("schritt13")


def main() -> None:
    net, _wide = S13._net()
    end = 195
    fit = S13.A8._join(end - 5, end)
    past = S13.A8._join(0, end - 5)
    rows = []
    for key in sorted(fit):
        raw = fit[key]
        earlier = past.get(key)
        params = S13.parameters(raw, earlier)
        whole = S13._whole(raw, earlier)
        gaze = np.unique(S13._project(whole, *params).astype(np.float32))
        if gaze.size > SAMPLE:
            gaze = gaze[np.linspace(0, gaze.size - 1, SAMPLE).astype(int)]
        token = S13._token(key)
        rates = {}
        if gaze.size >= 2:
            for how in ("mul0", "mul1", "add"):
                _pre, key_rows = S13._forward(net, token, gaze.astype(np.float64), how)
                rates[how] = _adjacent(key_rows)
        else:
            rates = {"mul0": 1.0, "mul1": 1.0, "add": 1.0}
        rows.append((key, gaze.size, rates))
        print(f"{key} n {gaze.size} mul0 {rates['mul0']:.3f} mul1 {rates['mul1']:.3f} add {rates['add']:.3f}", flush=True)
    token = S13._token("depth_version")
    gaps = {
        how: S13._pair(net, how, (token, 10.0), (token, 20.0))["rel"]
        for how in ("mul0", "mul1", "add")
    }
    small = {
        how: S13._pair(net, how, (token, 0.01), (token, 0.02))["rel"]
        for how in ("mul0", "mul1", "add")
    }
    lines = _decide(rows, gaps, small)
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _adjacent(keys: np.ndarray) -> float:
    scale = np.linalg.norm(keys, axis=1)
    scale = 0.5 * (scale[:-1] + scale[1:])
    gap = np.linalg.norm(np.diff(keys, axis=0), axis=1)
    rel = np.divide(gap, scale, out=np.zeros_like(gap), where=scale > 0)
    return float(np.mean(rel >= APART))


def _decide(rows: list, gaps: dict, small: dict) -> list[str]:
    lines = ["step 14 keep-rate, adjacent keys, relative L2 >= 1e-4"]
    medians = {}
    for how in ("mul0", "mul1", "add"):
        medians[how] = float(np.median([rates[how] for _key, _n, rates in rows]))
        lines.append(f"median {how} {medians[how]:.4f}")
    clocks = {how: dict(rows)[key] if False else None for how in ()}
    by_key = {key: rates for key, _n, rates in rows}
    for key in ("depth_ts_ns", "depth_cts_ns", "depth_version", "ticker_hold_vol", "deal_trade_id"):
        if key not in by_key:
            continue
        rates = by_key[key]
        lines.append(
            f"{key} mul0 {rates['mul0']:.4f} mul1 {rates['mul1']:.4f} add {rates['add']:.4f}"
        )
    for how in ("mul0", "mul1", "add"):
        lines.append(f"10vs20 {how} rel {gaps[how]:.4g}  0.01vs0.02 rel {small[how]:.4g}")
    winner = "mul1" if medians["mul1"] >= medians["add"] else "add"
    if abs(medians["mul1"] - medians["add"]) < 0.01:
        clock = by_key.get("depth_ts_ns", {})
        if abs(clock.get("mul1", 0) - clock.get("add", 0)) < 0.01:
            winner = "mul1"
        else:
            winner = "mul1" if clock.get("mul1", 0) >= clock.get("add", 0) else "add"
    lines.append(f"winner {winner}")
    clock_rate = by_key.get("depth_ts_ns", {}).get(winner, 0.0)
    passed = (
        medians[winner] >= 0.95
        and clock_rate >= 0.90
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
