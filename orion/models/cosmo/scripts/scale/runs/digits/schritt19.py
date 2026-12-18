"""Step 19: step 18 with one fixed width for every clock. Cache only.

``W = 2^8 * 1 ms`` = 0.256 s for every clock, not the series fit gap. Fine is ``x - center``
folded into ``[-W/2, W/2)``, divided by ``W/4``. The window index ``i`` is split:
``mid_k = ((q_k mod 64) - 32) / 16`` with ``q_0 = i``, ``q_{k+1} = floor(q_k / 64)``, until every
``|q_L| < 32``; the last piece is ``q_L / 16``. Always four channels: fine, two mids, top. A
band that needs fewer levels gets 0 in the missing higher channels. No division by the band span.

Look of channel 0 (fine) is ``net.look.weight`` of the fresh ``Net`` seed 0. Look of channel
``k >= 1`` is ``randn(width, 1)`` from ``torch.Generator`` seed ``k``. Bias ones for every channel.
Injection ``before``: ``k(norm1(sum_k embed * look_k(v_k)))``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from orion.models.cosmo.scripts.scale.runs.digits import schritt17 as S17

S13 = S17.S13
HERE = Path(__file__).resolve().parent
SERIES = ("depth_ts_ns", "depth_cts_ns", "deal_ts_ns", "deal_cts_ns")
BAR = SERIES
WIDTH = 2.0**8 * 1_000_000
CHANNELS = 4
BASE = 64
HALF = 32
SUB = 2e6
APART = 1e-3
CHUNK = 50_000
GRID = 41
CROSS = 4000

RUNS = {
    1: {"inject": "before", "out": "schritt19.txt"},
}


# ---------------------------------------------------------------- encoding


def _levels(index: np.ndarray) -> int:
    q = index.copy()
    levels = 0
    while np.any(np.abs(q) >= HALF):
        q = np.floor_divide(q, BASE)
        levels += 1
    return levels


def _pieces(index: np.ndarray, levels: int) -> np.ndarray:
    """Columns ``mid_0 .. mid_{L-1}, top``, one row per index."""

    q = index.astype(np.int64).copy()
    out = []
    for _ in range(levels):
        out.append((np.mod(q, BASE) - HALF) / 16.0)
        q = np.floor_divide(q, BASE)
    out.append(q / 16.0)
    return np.stack(out, axis=1)


def _index(pieces: np.ndarray) -> np.ndarray:
    pieces = np.asarray(pieces, dtype=np.float64)
    levels = pieces.shape[1] - 1
    total = np.rint(pieces[:, -1] * 16).astype(np.int64) * BASE**levels
    for k in range(levels):
        total += (np.rint(pieces[:, k] * 16).astype(np.int64) + HALF) * BASE**k
    return total


def _padded(index: np.ndarray, levels: int) -> np.ndarray:
    pieces = _pieces(index, levels)
    if pieces.shape[1] > CHANNELS - 1:
        raise SystemExit(f"band needs {levels} levels, more than {CHANNELS} channels hold")
    pad = np.zeros((pieces.shape[0], CHANNELS - 1 - pieces.shape[1]))
    return np.column_stack([pieces, pad])


def _channels(raw: np.ndarray, enc: dict, levels: int) -> tuple[np.ndarray, np.ndarray]:
    index, folded = S17._fold(raw, enc["center"], enc["W"])
    fine = folded / (enc["W"] / 4)
    return index, np.column_stack([fine, _padded(index, levels)])


def _rebuild(chan: np.ndarray, enc: dict, levels: int) -> np.ndarray:
    chan = np.asarray(chan, dtype=np.float64)
    return enc["center"] + _index(chan[:, 1 : levels + 2]) * enc["W"] + chan[:, 0] * (enc["W"] / 4)


# ---------------------------------------------------------------- net


def _looks(net, count: int) -> list[torch.Tensor]:
    looks = [net.look.weight.detach()]
    for seed in range(1, count):
        gen = torch.Generator().manual_seed(seed)
        looks.append(torch.randn(net.width, 1, generator=gen))
    return looks


def _keys(net, looks, token, chan: np.ndarray, inject: str) -> np.ndarray:
    layer = net.decoder.layers[0]
    ones = torch.ones(net.width)
    tokens = np.broadcast_to(np.asarray(token), (chan.shape[0],))
    out = []
    with torch.no_grad():
        for lo in range(0, chan.shape[0], CHUNK):
            part = torch.tensor(np.asarray(chan[lo : lo + CHUNK], dtype=np.float32))
            ids = torch.tensor(np.ascontiguousarray(tokens[lo : lo + CHUNK]), dtype=torch.long).view(1, -1)
            embed = net.embed(ids)
            terms = [
                embed * torch.nn.functional.linear(part[:, c].view(1, -1, 1), looks[c], ones)
                for c in range(part.shape[1])
            ]
            if inject == "before":
                key = layer.k(layer.norm1(sum(terms)))
            else:
                raise ValueError(inject)
            out.append(key[0].numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- measure


def _close_pairs(whole: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left, right = [], []
    lag = 1
    while lag < whole.size:
        near = np.flatnonzero(whole[lag:] - whole[:-lag] < SUB)
        if near.size == 0:
            break
        left.append(near)
        right.append(near + lag)
        lag += 1
    if not left:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    return np.concatenate(left), np.concatenate(right)


def _series(net, key: str, fit: np.ndarray, past: np.ndarray | None, run: dict) -> tuple[list[str], dict]:
    whole = S13._whole(fit, past)
    enc = S17._encoding(fit, whole, 8)
    enc["W"] = WIDTH
    index, _folded = S17._fold(whole, enc["center"], enc["W"])
    levels = _levels(index)
    _index_again, chan = _channels(whole, enc, levels)
    chan32 = chan.astype(np.float32)
    looks = _looks(net, chan.shape[1])
    token = S13._token(key)
    out = [f"-- {key}  fit {fit.size}  band distinct {whole.size}"]
    out.append(
        f"   center {enc['center']!r}  smallest fit gap {enc['fit_gap']:.0f} (not used)  W {enc['W']:.6g} ns  "
        f"strain (band gap) {enc['strain_band'] / S17.STRAIN:.3g} x 2^22"
    )
    out.append(
        f"   window index {int(index.min())}..{int(index.max())}  levels {levels} -> channels fine, "
        + ", ".join(f"mid_{k}" for k in range(levels))
        + ", top"
        + ", 0" * (CHANNELS - 2 - levels)
    )
    for c in range(chan.shape[1]):
        out.append(f"   channel {c} range [{chan[:, c].min():.6g}, {chan[:, c].max():.6g}]  distinct float32 {np.unique(chan32[:, c]).size}")
    assert np.array_equal(_index(chan[:, 1 : levels + 2]), index)

    for name, source in (("float64", chan), ("float32", chan32)):
        back = _rebuild(source, enc, levels)
        err = np.abs(back - whole)
        legal = S17._legal(whole, back)
        order = np.argsort(back, kind="mergesort")
        kept = int(np.sum(np.diff(back[order]) > 0))
        out.append(
            f"   rebuild from {name} channels: legal {int(legal.sum())}/{whole.size}  max abs err {err.max():.4g} ns  "
            f"max rel err {np.max(err / np.abs(whole)):.3g}  rebuilt adjacent distinct {kept}/{whole.size - 1}"
        )

    keys = _keys(net, looks, token, chan, run["inject"])
    left, right = _close_pairs(whole)
    rel_close = S17._rel(keys[left], keys[right])
    lag = right - left
    same_in = int(np.sum(np.all(chan32[left] == chan32[right], axis=1)))
    same_key = int(np.sum(np.all(keys[left] == keys[right], axis=1)))
    edge = int(np.sum(index[left] != index[right]))
    out.append(
        f"   pairs under 2 ms: {left.size} (lag 1 {int(np.sum(lag == 1))}, lag >1 {int(np.sum(lag > 1))}, across a window edge {edge}); "
        f"identical float32 channels {same_in}, identical float32 keys {same_key}"
    )
    out.append(f"   pairs under 2 ms rel key: {S17._stats(rel_close)}")

    params = S13.parameters(fit, past)
    gaze = S13._project(whole, *params)
    merged = np.flatnonzero(np.diff(gaze.astype(np.float32)) == 0)
    lag1 = {int(i) for i in left[lag == 1]}
    inside = int(sum(int(i) in lag1 for i in merged))
    rel_m = S17._rel(keys[merged], keys[merged + 1])
    out.append(f"   installed float32 merges {merged.size}: inside the under-2-ms pairs {inside}; rel key {S17._stats(rel_m)}")

    rows = np.unique(keys, axis=0).shape[0]
    out.append(f"   distinct float32 keys over the band {rows} of {whole.size}")

    grid = np.linspace(-2, 2, GRID, endpoint=False)
    windows = np.arange(index.min(), index.max(), dtype=np.int64)
    fine_rep = np.tile(grid, windows.size)
    a = np.column_stack([fine_rep, _padded(np.repeat(windows, GRID), levels)])
    b = np.column_stack([fine_rep, _padded(np.repeat(windows + 1, GRID), levels)])
    rel_next = S17._rel(_keys(net, looks, token, a, run["inject"]), _keys(net, looks, token, b, run["inject"]))
    carry = np.repeat(np.mod(windows, BASE) == BASE - 1, GRID)
    out.append(
        f"   same fine, neighbor windows i vs i+1, every i in {int(index.min())}..{int(index.max()) - 1}, {GRID} fine values: "
        f"{S17._stats(rel_next)}"
    )
    out.append(
        f"     without a carry {S17._stats(rel_next[~carry])}; with a carry {S17._stats(rel_next[carry])}"
    )
    return out, {
        "close": rel_close,
        "merged": merged.size,
        "inside": inside,
        "next": rel_next,
        "legal": int(S17._legal(whole, _rebuild(chan32, enc, levels)).sum()) + int(S17._legal(whole, _rebuild(chan, enc, levels)).sum()),
        "n": whole.size,
        "chan": chan,
        "levels": levels,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=int, default=1, choices=sorted(RUNS))
    run = RUNS[parser.parse_args().run]
    net, _wide = S13._net()
    lines = [
        "step 19 fine + base-64 window pieces, own look per channel, fresh Net seed 0, cache /tmp/starbit-skala-2",
        f"cut ending minute 195 (fit 190..194, past 0..189); W = 2^8 * 1 ms = {WIDTH:.0f} ns for every clock; {CHANNELS} channels; injection " + run["inject"],
        "look channel 0 = net.look.weight (Net seed 0, N(0,1)); look channel k>=1 = randn(width,1) torch.Generator seed k; bias ones",
        "rel = L2(key a - key b) / mean key norm, first-layer k(norm1(.)) all heads, float32 net",
    ]
    looks = _looks(net, 4)
    lines.append(
        "look first entries: " + "; ".join(f"ch{c} " + ",".join(f"{float(x):.4f}" for x in looks[c][:3, 0]) for c in range(4))
    )
    lines.append(S17._check_one_channel(net))
    print("\n".join(lines), flush=True)
    fit = S13.A8._join(190, 195, set(SERIES))
    past = S13.A8._join(0, 190, set(SERIES))
    found = {}
    for key in SERIES:
        if key not in fit:
            lines.append(f"-- {key} not in the cache for this cut")
            continue
        got, found[key] = _series(net, key, fit[key], past.get(key), run)
        lines.extend(got)
        print("\n".join(got), flush=True)

    rng = np.random.default_rng(0)
    cross = []
    for key, other in (
        ("depth_ts_ns", "depth_cts_ns"),
        ("depth_cts_ns", "depth_ts_ns"),
        ("depth_ts_ns", "depth_version"),
        ("deal_ts_ns", "deal_cts_ns"),
        ("deal_cts_ns", "depth_cts_ns"),
    ):
        chan = found[key]["chan"]
        pick = chan[np.sort(rng.choice(chan.shape[0], size=min(CROSS, chan.shape[0]), replace=False))]
        looks = _looks(net, pick.shape[1])
        rel = S17._rel(
            _keys(net, looks, S13._token(key), pick, run["inject"]),
            _keys(net, looks, S13._token(other), pick, run["inject"]),
        )
        cross.append(rel)
        lines.append(f"-- tokens {key} vs {other}, identical channel values of {pick.shape[0]} {key} band stamps: rel {S17._stats(rel)}")
    cross = np.concatenate(cross)
    dv = S13._token("depth_version")
    ten = S13._pair(net, "mul1", (dv, 10.0), (dv, 20.0))["rel"]
    lines.append(f"-- gaze 10 vs 20, token depth_version, one channel (mul1, look channel 0): rel {ten:.4g}")

    lines.append("")
    lines.append("== bar (" + ", ".join(BAR) + ")")
    passed = bool(cross.min() >= APART and ten >= APART)
    for key in BAR:
        got = found[key]
        checks = {
            "every pair under 2 ms rel >= 1e-3": bool(got["close"].size and got["close"].min() >= APART),
            "same fine, neighbor windows rel >= 1e-3": bool(got["next"].min() >= APART),
            "old float32 merges inside the under-2-ms pairs": got["inside"] == got["merged"],
            "rebuild legal float32 and float64": got["legal"] == 2 * got["n"],
        }
        for name, ok in checks.items():
            lines.append(f"   {key} {name}: {ok}")
        passed = passed and all(checks.values())
    lines.append(f"   two tokens, identical channel values rel >= 1e-3: {bool(cross.min() >= APART)} (min {cross.min():.4g})")
    lines.append(f"   10 vs 20 one channel rel >= 1e-3: {ten >= APART}")
    lines.append("pass" if passed else "fail")
    text = "\n".join(lines) + "\n"
    (HERE / run["out"]).write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()
